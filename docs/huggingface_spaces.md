# Hugging Face Spaces Deployment Feasibility Assessment

## Summary Verdict

Deploying **DocuMind AI** on Hugging Face Spaces is **technically feasible as a single-container Docker Space**, **but not recommended as a zero-change replacement for the local Docker Compose stack** on the free `cpu-basic` tier due to Ollama (`qwen2.5:3b`) RAM and CPU latency constraints.

Local Docker Compose (`compose.yaml`) remains the primary deployment target.

---

## Evaluation Across Key Criteria

| Dimension | Local Docker Compose (`compose.yaml`) | Hugging Face Spaces (`cpu-basic` Free Tier) | Impact / Recommendation |
| :--- | :--- | :--- | :--- |
| **Container Model** | Multi-service (`frontend`, `backend`, `ollama`, `ollama-init`) | Single container exposing port `7860` only | Requires bundling Ollama, FastAPI, and Streamlit inside one `Dockerfile` (`deploy/huggingface/Dockerfile`). |
| **CPU & RAM** | Host-dependent (8–16+ GB RAM recommended) | `cpu-basic`: 2 vCPUs, 16 GB RAM | `all-MiniLM-L6-v2` (~90 MB) + `ms-marco-MiniLM-L6-v2` (~90 MB) + `qwen2.5:3b` (~2.0–2.5 GB weights + runtime memory) consume ~4–6 GB RAM. CPU-only Qwen inference takes ~10–40s per prompt; `cpu-upgrade` or GPU Space improves responsiveness. |
| **Startup Time** | Cached in named volumes after first pull | Cold rebuilds pull `qwen2.5:3b` + HF models if not pre-baked or persisted | Cold start can take several minutes on first boot while pulling `qwen2.5:3b`. |
| **Storage Persistence** | Named volumes (`storage_data`, `ollama_data`, `hf_cache`) survive `docker compose down` | Ephemeral disk on free tier; paid **Persistent Storage** (`/data`) required to retain PDFs/ChromaDB across sleeps | Map `STORAGE_DIR=/data/storage` and `OLLAMA_MODELS=/data/ollama` when Persistent Storage is enabled. |
| **Privacy & Isolation** | Runs locally on user's machine; private documents never leave host | Public Spaces share one instance across visitors | **Do not upload confidential PDFs to a public Space** unless authentication and per-session isolated workspaces are enforced. |
| **Why Not Swap Ollama for Paid APIs?** | 100% local, zero API key cost, private inference | Paid hosted LLM APIs reduce RAM/CPU needs at the cost of external data egress and ongoing API billing | Keep Ollama as the default local architecture; only switch if moving to a managed inference endpoint with explicit user consent. |

---

## Prepared Hugging Face Docker Space Files

A separate single-container configuration is provided in `deploy/huggingface/`:

- `deploy/huggingface/Dockerfile`
- `deploy/huggingface/entrypoint.sh`

### How to Deploy Manually (Only When Explicitly Desired)

1. Create a new **Docker** Space on Hugging Face (select **CPU Upgrade** or **GPU** hardware if fast Qwen inference is needed, and attach **Persistent Storage** mounted at `/data` if retention across restarts is required).
2. Add the Space YAML metadata block at the top of the Space's `README.md`:
   ```yaml
   ---
   title: DocuMind AI Hybrid RAG
   emoji: 📄
   colorFrom: teal
   colorTo: blue
   sdk: docker
   app_port: 7860
   ---
   ```
3. Push the repository with `deploy/huggingface/Dockerfile` copied to the Space root `Dockerfile` (and `deploy/huggingface/entrypoint.sh` copied to `/app/entrypoint.sh`).
4. Note: Because HF Spaces routes traffic to port `7860`, FastAPI PDF download links (`PUBLIC_BACKEND_URL`) should be treated as internal unless routed via Streamlit download buttons (which `Prepare PDF Download` and `Preview Page` already support via the backend HTTP client!).
