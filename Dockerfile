# Career Q&A app for running locally. The Hugging Face Space uses the Gradio SDK on ZeroGPU instead
# (see README.md). Here, answers come from Hugging Face Inference Providers, so no chat model is
# downloaded; set HF_TOKEN in .env.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/user/.cache/huggingface \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False \
    EMBED_MODEL=BAAI/bge-small-en-v1.5 \
    LLM_BACKEND=api

# Run as an unprivileged user.
RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app

COPY requirements.txt .
# CPU-only PyTorch keeps the image small; there is no GPU in a local container.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt gradio==6.34.0

USER user
# Download the small embedding model at build time, so the container starts without fetching it.
RUN python -c "import os; from sentence_transformers import SentenceTransformer; SentenceTransformer(os.environ['EMBED_MODEL'])"

COPY --chown=user about_me ./about_me
COPY --chown=user data ./data
COPY --chown=user static ./static
COPY --chown=user app.py .

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=4)"
CMD ["python", "app.py"]
