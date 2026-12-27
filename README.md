# AI Product Creative Generation Workflow

A multi-agent LangGraph pipeline for ecommerce brands: give it a product URL (or a CSV of URLs) and it scrapes the product, generates ad strategy and prompts, creates candidate images in ComfyUI, selects the best frame per theme, and optionally animates approved frames into short videos.

For full system design, internals, config reference, observability schema, and known gaps, see [architecture.txt](architecture.txt).

## Pipeline

```text
[Product URL]
  -> Agent 1: Research (Playwright + Ollama + reference photo)
  -> Guardrails (page validity + Llama Guard 3)
  -> Agent 2: Creative Strategy (Groq)
  -> Agent 3: Prompt Generation (Groq)
  -> Agent 4: Image Generation (ComfyUI SDXL)
  -> Agent 5: Image Selection (Ollama vision critic)
  -> [Human review: scripts/review.py]
  -> Agent 6: Video Generation (ComfyUI CogVideoX-2B img2vid)
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
pip install aiosqlite langgraph-checkpoint-sqlite
playwright install chromium
```

### 2. Configure `.env`

```bash
# Required for Agents 2 & 3 (Groq)
GROQ_API_KEY=your-key-here

# Local Ollama (Agents 1, 5, and Guardrails)
OLLAMA_HOST=http://localhost:11434
OLLAMA_RESEARCH_MODEL=qwen3.5:4b

# Local ComfyUI (Agents 4 & 6)
COMFYUI_SERVER=http://127.0.0.1:8188

# Optional: Tavily market research (off by default)
# TAVILY_API_KEY=your-key-here
# ENABLE_TAVILY_MARKET_RESEARCH=true

# Optional: Langfuse tracing (self-hosted stack in observability/)
# LANGFUSE_PUBLIC_KEY=pk-lf-local-creative-workflow
# LANGFUSE_SECRET_KEY=sk-lf-local-creative-workflow
# LANGFUSE_BASE_URL=http://localhost:3000
```

### 3. Pull local models

```bash
ollama pull qwen3.5:4b
ollama show qwen3.5:4b      # confirm "vision" appears under Capabilities
ollama pull llama-guard3:1b
```

### 4. ComfyUI requirements

- **Agent 4 (images):** ComfyUI running with `juggernautXL_ragnarok.safetensors` (core nodes only).
- **Agent 6 (videos, optional):** `kijai/ComfyUI-CogVideoXWrapper` custom node, `NimVideo/cogvideox-2b-img2vid`, and an **API-format** workflow JSON at `workflows/cogvideox-2b-img2vid-workflow-API.json`.

## Running

### Batch or single URL (Agents 1–5, stops before video)

```bash
# Interactive: prompts for visual themes and total images per product
python scripts/run_batch.py test_urls.csv

# Specify counts directly (e.g. 5 images across 2 themes -> [3, 2])
python scripts/run_batch.py test_urls.csv --themes 2 --images 5

# Ignore saved checkpoints and re-run from scratch
python scripts/run_batch.py test_urls.csv --fresh

# Single URL or stop early
python scripts/run_batch.py https://example-store.com/products/widget --stop-after prompts

# Prioritize specific URLs / force sequential execution
python scripts/run_batch.py test_urls.csv --high urgent.csv --concurrency 1
```

### Review selected images

```bash
python scripts/review.py outputs/batch_results_<timestamp>.csv
```

Per theme: `y` approve, `n` replace from other candidates, `s` skip, `a` approve rest, `v` view image.

### Generate videos (Agent 6, optional)

Video generation is intentionally separate because it takes ~15–28 min/product on a 6 GB RTX 3050.

```bash
python scripts/generate_videos.py --from-results outputs/batch_results_<timestamp>.csv \
    --approvals outputs/approvals_<timestamp>.csv

# Or target specific rows / URLs
python scripts/generate_videos.py --from-results outputs/batch_results_<timestamp>.csv --rows 1,3
python scripts/generate_videos.py https://example-store.com/products/widget
```

### Standalone Agent 1 check

```bash
python main.py https://example-store.com/products/widget
```

## Key Outputs

- `outputs/reference_images/<slug>/ref.<ext>` — downloaded variant product photo
- `outputs/checkpoints/<slug>/<stage>.json` — flat-JSON stage checkpoints (stages 1, 2, 3, 5, guardrails)
- `outputs/checkpoints/langgraph_checkpoints.db` — SQLite mid-loop checkpoints (stages 4 & 6)
- `outputs/generated_images/<slug>/<run_id>/theme_<n>/` — candidate images
- `outputs/generated_videos/<slug>/<run_id>/theme_<n>/` — generated videos
- `outputs/batch_results_<timestamp>.csv` — per-row-flushed run manifest

## Common Config Overrides (`app/core/config.py`)

| Env Var | Default | Purpose |
|---|---|---|
| `NUM_VISUAL_THEMES` | unset (2–3 auto) | Exact visual themes per product |
| `TOTAL_IMAGES_PER_PRODUCT` | `5` | Candidate images split evenly across themes |
| `COMFYUI_CFG` | `5.0` | SDXL CFG scale |
| `IMAGE_SELECTION_SCORE_THRESHOLD` | `65` | Below this, picks are flagged for review |
| `ENABLE_TAVILY_MARKET_RESEARCH` | `false` | Enable Tavily trend/competitor lookup for copy |
| `MAX_CONCURRENT_PRODUCTS` | `3` | In-flight products (GPU remains serialized) |
| `GPU_PROFILE` | `laptop_6gb` | `laptop_6gb` evicts on swap; `co_resident` keeps both loaded |

## Observability (Optional)

```bash
docker compose --env-file observability/langfuse.env -f observability/docker-compose.langfuse.yml up -d
# UI at http://localhost:3000
```

See [observability/observability.md](observability/observability.md) for Langfuse details and ComfyUI GPU metrics.

## Tests

```bash
pytest tests --ignore=tests/test_groq.py
```

## Further Reading

- [architecture.txt](architecture.txt) — full pipeline architecture, config table, file map, and known gaps
- Per-agent design notes: `app/agents/*/*.md`
- Observability design: [observability/observability.md](observability/observability.md)
