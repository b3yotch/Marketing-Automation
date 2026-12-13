"""
In-process fake of the two local services the pipeline talks to.

`FakeComfy` stands in for ComfyUI's HTTP API and, on the same base URL, the
small subset of Ollama's API that `app/core/gpu_manager.py` uses - so one
object can play both providers in tests.

What it models
--------------
* ComfyUI: `POST /prompt`, `GET /history[/{id}]`, `GET /queue`,
  `POST /queue` (delete), `POST /interrupt`, `GET /view`,
  `POST /upload/image`, `GET /object_info/...`, `GET /system_stats`.
  The first unfinished prompt is "running", the rest are "pending" - the
  same queue semantics the real server exposes.
* Ollama: `GET /api/ps` (loaded models) and `POST /api/generate` with
  `keep_alive=0` (unload), which is all the GPU manager needs.

What it cannot show
-------------------
That a real Ollama/ComfyUI actually releases VRAM, or what a real ComfyUI
0.28.0 records in `/history` for an interrupted job. Timestamps here are
synthetic and only need to be internally consistent.

`Scenario` describes one behaviour per queued prompt:
    {"kind": "success"|"error"|"never",
     "ready_after": seconds,     # time from start to a history entry
     "drop_polls": N}            # first N /history polls return HTTP 500
Extra keyword arguments (e.g. `video=True`) are defaults for every
behaviour.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

# 1x1 transparent PNG, enough for /view round-trips.
_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


class Scenario:
    """One behaviour dict per prompt, plus defaults applied to all of them."""

    def __init__(self, behaviors, **defaults):
        self.behaviors = [dict(b) for b in behaviors]
        self.defaults = dict(defaults)

    def behavior_for(self, index: int) -> dict:
        if not self.behaviors:
            base: dict = {}
        else:
            base = dict(self.behaviors[min(index, len(self.behaviors) - 1)])
        return {**self.defaults, **base}


class FakeComfy:
    def __init__(self, scenario: Scenario | None = None):
        self.scenario = scenario or Scenario([{"kind": "success"}])
        self.lock = threading.RLock()

        # Ollama side.
        self.ollama_loaded: list[str] = []
        self.events: list[str] = []
        self.unload_bodies: list[dict] = []
        self.fail_unload: set[str] = set()
        self.free_bodies: list[dict] = []
        self.free_status = 200

        # ComfyUI side.
        self.interrupts = 0
        self.interrupt_bodies: list[dict] = []
        self.deletes: list[str] = []
        self.cancelled: set[str] = set()
        self.polls: dict[str, int] = {}

        self._prompts: dict[str, dict] = {}
        self._pending: list[str] = []
        self._running: str | None = None
        self._history: dict[str, dict] = {}
        self._counter = 0

        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # silence test output
                pass

            def do_GET(self):
                fake._handle(self, "GET")

            def do_POST(self):
                fake._handle(self, "POST")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="fake-comfy", daemon=True
        )
        self._thread.start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    # -- lifecycle ----------------------------------------------------------
    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    # -- request plumbing ---------------------------------------------------
    def _body(self, handler) -> bytes:
        length = int(handler.headers.get("Content-Length") or 0)
        return handler.rfile.read(length) if length else b""

    def _json_body(self, handler) -> dict:
        raw = self._body(handler)
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}

    def _send(self, handler, status: int, payload=None, raw: bytes | None = None) -> None:
        data = raw if raw is not None else json.dumps(payload if payload is not None else {}).encode()
        handler.send_response(status)
        if raw is not None:
            handler.send_header("Content-Type", "application/octet-stream")
        else:
            handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    def _handle(self, handler, method: str) -> None:
        path = urlparse(handler.path).path
        try:
            if path == "/api/ps" and method == "GET":
                self._ollama_ps(handler)
            elif path == "/api/generate" and method == "POST":
                self._ollama_generate(handler)
            elif path == "/free" and method == "POST":
                self._free(handler)
            elif path == "/prompt" and method == "POST":
                self._queue_prompt(handler)
            elif path.startswith("/history") and method == "GET":
                self._history_get(handler, path)
            elif path == "/queue" and method == "GET":
                self._queue_get(handler)
            elif path == "/queue" and method == "POST":
                self._queue_post(handler)
            elif path == "/interrupt" and method == "POST":
                self._interrupt(handler)
            elif path.startswith("/object_info/") and method == "GET":
                self._object_info(handler)
            elif path == "/system_stats" and method == "GET":
                self._send(handler, 200, self._system_stats())
            elif path == "/view" and method == "GET":
                self._send(handler, 200, raw=_PNG)
            elif path == "/upload/image" and method == "POST":
                self._upload_image(handler)
            else:
                self._send(handler, 404, {"error": f"no route for {method} {path}"})
        except Exception as exc:  # keep the fake from killing its handler thread
            self._send(handler, 500, {"error": f"{type(exc).__name__}: {exc}"})

    # -- Ollama -------------------------------------------------------------
    def _ollama_ps(self, handler) -> None:
        with self.lock:
            self.events.append("ps")
            models = [{"name": name, "model": name} for name in self.ollama_loaded]
        self._send(handler, 200, {"models": models})

    def _ollama_generate(self, handler) -> None:
        body = self._json_body(handler)
        model = body.get("model")
        with self.lock:
            self.unload_bodies.append(body)
            if "prompt" in body:
                # Not used by the GPU tests, but keep a generate call plausible.
                self._send(handler, 200, {"model": model, "response": "", "done": True})
                return
            if model in self.fail_unload:
                self._send(handler, 500, {"error": f"cannot unload {model!r}"})
                return
            if model in self.ollama_loaded:
                self.ollama_loaded.remove(model)
            self.events.append(f"unload:{model}")
        self._send(handler, 200, {"model": model, "response": "", "done": True})

    def _free(self, handler) -> None:
        body = self._json_body(handler)
        with self.lock:
            self.free_bodies.append(body)
            status = self.free_status
            if status < 400:
                self.events.append("free")
        if status >= 400:
            self._send(handler, status, {"error": "free failed"})
        else:
            self._send(handler, 200, {})

    # -- ComfyUI queue ------------------------------------------------------
    def _queue_prompt(self, handler) -> None:
        body = self._json_body(handler)
        workflow = body.get("prompt") or {}
        with self.lock:
            prompt_id = f"p{self._counter}"
            number = self._counter
            self._counter += 1
            self._prompts[prompt_id] = {
                "id": prompt_id,
                "number": number,
                "workflow": workflow,
                "behavior": self.scenario.behavior_for(number),
                "state": "pending",
                "created": time.time(),
                "started": None,
            }
            self._pending.append(prompt_id)
            self._advance()
        self._send(
            handler,
            200,
            {"prompt_id": prompt_id, "number": number, "node_errors": {}},
        )

    def _advance(self) -> None:
        """Start the first pending prompt if nothing is running (lock held)."""
        if self._running is None and self._pending:
            self._running = self._pending.pop(0)
            prompt = self._prompts[self._running]
            prompt["state"] = "running"
            prompt["started"] = time.time()

    def _maybe_complete(self) -> None:
        """Finish the running prompt when its behaviour says it is ready."""
        now = time.time()
        self._advance()
        if self._running is None:
            return
        prompt = self._prompts[self._running]
        behavior = prompt["behavior"]
        kind = behavior.get("kind", "success")
        ready_after = float(behavior.get("ready_after", 0.0))
        if kind in ("success", "error") and now - (prompt["started"] or now) >= ready_after:
            self._finish(self._running, kind, now)
            self._running = None
            self._advance()

    def _finish(self, prompt_id: str, kind: str, now: float) -> None:
        prompt = self._prompts[prompt_id]
        behavior = prompt["behavior"]
        start_ms = int((prompt["started"] or now) * 1000)
        end_ms = int(now * 1000)
        outputs: dict = {}
        if kind == "success":
            if behavior.get("video"):
                outputs = {
                    "9": {
                        "gifs": [
                            {
                                "filename": f"video_{prompt['number']:05d}_.mp4",
                                "subfolder": "",
                                "type": "output",
                            }
                        ]
                    }
                }
            else:
                outputs = {
                    "7": {
                        "images": [
                            {
                                "filename": f"agent4_{prompt['number']:05d}_.png",
                                "subfolder": "",
                                "type": "output",
                            }
                        ]
                    }
                }
            final_event = "execution_success"
            status_str = "success"
        elif kind == "error":
            final_event = "execution_error"
            status_str = "error"
        else:  # interrupted
            final_event = "execution_interrupted"
            status_str = "success"

        self._history[prompt_id] = {
            "prompt": [
                prompt["number"],
                prompt_id,
                prompt["workflow"],
                {"create_time": int(prompt["created"] * 1000)},
                outputs,
            ],
            "outputs": outputs,
            "status": {
                "status_str": status_str,
                "completed": kind != "error",
                "messages": [
                    ["execution_start", {"timestamp": start_ms}],
                    [final_event, {"timestamp": end_ms}],
                ],
            },
        }
        prompt["state"] = "done"

    def _history_get(self, handler, path: str) -> None:
        parts = [p for p in path.split("/") if p]
        prompt_id = parts[1] if len(parts) > 1 else None
        if prompt_id is None:
            with self.lock:
                self._maybe_complete()
                payload = dict(self._history)
            self._send(handler, 200, payload)
            return

        with self.lock:
            self.polls[prompt_id] = self.polls.get(prompt_id, 0) + 1
            prompt = self._prompts.get(prompt_id)
            drop = int((prompt or {}).get("behavior", {}).get("drop_polls", 0))
            if prompt is not None and self.polls[prompt_id] <= drop:
                self._send(handler, 500, {"error": "busy"})
                return
            self._maybe_complete()
            entry = self._history.get(prompt_id)
        self._send(handler, 200, {prompt_id: entry} if entry is not None else {})

    def _queue_item(self, prompt_id: str) -> list:
        prompt = self._prompts[prompt_id]
        return [prompt["number"], prompt_id, prompt["workflow"], {}, {}]

    def _queue_get(self, handler) -> None:
        with self.lock:
            self._maybe_complete()
            running = [self._queue_item(self._running)] if self._running else []
            pending = [self._queue_item(pid) for pid in self._pending]
        self._send(handler, 200, {"queue_running": running, "queue_pending": pending})

    def _queue_post(self, handler) -> None:
        body = self._json_body(handler)
        requested = body.get("delete") or []
        with self.lock:
            for prompt_id in requested:
                if prompt_id in self._pending:
                    self._pending.remove(prompt_id)
                    self.deletes.append(prompt_id)
                    self.cancelled.add(prompt_id)
                    prompt = self._prompts.get(prompt_id)
                    if prompt is not None:
                        prompt["state"] = "cancelled"
        self._send(handler, 200, {})

    def _interrupt(self, handler) -> None:
        body = self._json_body(handler)
        now = time.time()
        with self.lock:
            self.interrupts += 1
            self.interrupt_bodies.append(body)
            target_id = body.get("prompt_id")
            if self._running is not None and (target_id is None or target_id == self._running):
                prompt = self._prompts[self._running]
                # Pretend the running job had been on the GPU for two seconds, so
                # comfy_job_timing() has a plausible execution_interrupted span.
                prompt["started"] = now - 2.0
                self._finish(self._running, "interrupted", now)
                self.cancelled.add(self._running)
                self._running = None
                self._advance()
        self._send(handler, 200, {})

    def _object_info(self, handler) -> None:
        self._send(
            handler,
            200,
            {
                "CheckpointLoaderSimple": {
                    "input": {
                        "required": {
                            "ckpt_name": [["sd_xl_base_1.0.safetensors"], {}],
                        }
                    }
                }
            },
        )

    @staticmethod
    def _system_stats() -> dict:
        mib = 1024 * 1024
        return {
            "system": {
                "comfyui_version": "0.28.0-fake",
                "ram_free": 8 * 1024 * mib,
                "ram_total": 16 * 1024 * mib,
            },
            "devices": [
                {
                    "name": "fake-gpu",
                    "vram_free": 3 * 1024 * mib,
                    "torch_vram_total": 6 * 1024 * mib,
                    "torch_vram_free": 3 * 1024 * mib,
                }
            ],
        }

    def _upload_image(self, handler) -> None:
        raw = self._body(handler)
        name = "uploaded.png"
        marker = b'filename="'
        index = raw.find(marker)
        if index != -1:
            start = index + len(marker)
            end = raw.find(b'"', start)
            if end != -1:
                name = raw[start:end].decode("utf-8", "replace")
        self._send(handler, 200, {"name": name, "subfolder": "", "type": "input"})
