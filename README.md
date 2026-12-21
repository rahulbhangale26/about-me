---
title: Ask about Rahul's career
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
suggested_hardware: zero-a10g
pinned: false
short_description: Ask questions about Rahul Bhangale's professional journey
models:
  - Qwen/Qwen3-4B-Instruct-2507
  - BAAI/bge-small-en-v1.5
preload_from_hub:
  - Qwen/Qwen3-4B-Instruct-2507
  - BAAI/bge-small-en-v1.5
---

# About me: career Q&A

A small RAG app that answers questions about the professional journey of **Rahul Bhangale**, a Technical Lead based in Pune, India.

- GitHub: [rahulbhangale26](https://github.com/rahulbhangale26)
- LinkedIn: _add link_

## How it works

1. [`data/knowledge_base.md`](data/knowledge_base.md) is the only source. It is a public knowledge base, and each `##` section is one chunk. A `Role:` line under a heading records how Rahul took part: `built` (he did the work himself), `contributed` (he worked on it with a team) or `guided` (a team member did the work under his lead).
2. Each question is embedded on the CPU with [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), in a helper process: on ZeroGPU, PyTorch work in the app's main process can stop the GPU workers from seeing a GPU. Section vectors are stored with [`sqlite-vec`](https://github.com/asg017/sqlite-vec) in `data/embeddings.db`, rebuilt when the knowledge base or model changes. The closest sections are kept, with a small boost when the question names a company or says how Rahul took part ("built", "guided").
3. A small open chat model writes the answer from those sections only: [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) on the Space. The system prompt asks it to keep the built, contributed and guided wording exact. A small model can still mix them up, so the source chips under each answer always show the true role.
4. The answer streams into a Gradio page with a clean light theme. While the app is working, a gradient flows across the chat card; it stays still when Reduce Motion is on. Each answer lists its sources with their role tags.

## On Hugging Face: a Gradio Space on ZeroGPU

The front matter above configures the Space. ZeroGPU attaches a shared GPU only while an answer is being written (`@spaces.GPU` in [`about_me/local_llm.py`](about_me/local_llm.py)). No token or paid inference is needed.

- **Account:** a free account with a verified email that is over 30 days old can host up to 2 ZeroGPU Spaces. PRO can host 10, with more GPU time.
- **Visitor quota:** each visitor gets a few free GPU minutes a day: 2 minutes without signing in, more when signed in to Hugging Face. Each answer reserves 20 seconds and usually uses a few. When a visitor's time runs out, the app says so.
- **Setup:** create a Gradio Space, choose **ZeroGPU** hardware, then push this repository to it. Both models download while the Space builds (`preload_from_hub`): about 8 GB for Qwen3-4B and 134 MB for bge-small.
- **Where each model runs:** the chat model uses about 9 GB of the 48 GB ZeroGPU slice, only while writing. The embedding model stays on the CPU, so retrieval uses no GPU quota.

## Run it locally

Locally, no chat model is downloaded: answers come from Hugging Face Inference Providers (`LLM_BACKEND=api`), which needs a token. Copy `.env.example` to `.env` and set `HF_TOKEN`. Without it, the app still finds the matching sections and says the model is not set up. Only the small embedding model (about 134 MB) is downloaded.

### With Docker

```bash
docker compose up --build
```

Then open http://localhost:7860.

### With Python 3.12

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python app.py
```

Run the tests with `.venv/bin/python -m pytest`.

## Settings

| Variable | Default | What it does |
| --- | --- | --- |
| `LLM_BACKEND` | `local` on a Space, `api` elsewhere | `local` runs the chat model in the app (on ZeroGPU). `api` uses Hugging Face Inference Providers. |
| `HF_MODEL` | `Qwen/Qwen3-4B-Instruct-2507` (local), `Qwen/Qwen2.5-7B-Instruct` (api) | Chat model. |
| `HF_TOKEN` | none | Only for `LLM_BACKEND=api`. Keep it secret: in `.env`, never in the code. |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Embedding model for retrieval. `google/embeddinggemma-2` also works, with `sentence-transformers[image,audio,video]`. |
| `EMBEDDINGS_DB` | `data/embeddings.db` | The sqlite-vec file that stores the section vectors. |
| `DEVICE` | automatic | Force `cuda`, `mps` or `cpu`. |

## Layout

```
app.py                  Gradio app: layout, events, streaming
about_me/knowledge.py   Parses the knowledge base into sections
about_me/retrieval.py   Embedding search with a light keyword boost
about_me/generate.py    Prompt, and streaming from Inference Providers
about_me/local_llm.py   Chat model in the app, on ZeroGPU or locally
about_me/ui.py          Escaped HTML for the conversation and page
about_me/theme.py       Gradio theme (design tokens)
static/theme.css        Page styles and the working-state gradient
data/knowledge_base.md  The public knowledge base
```
