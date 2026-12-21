"""The embedding model, run in its own process.

On ZeroGPU, PyTorch computations in the app's main process (even on the CPU) can leave the GPU
workers unable to see a GPU ("No CUDA GPUs are available"). So the main process never runs the
embedding model itself: it sends texts to this helper process and gets vectors back.

Protocol, one JSON object per line: the parent writes a list of texts; the helper answers with
{"shape": [rows, dims], "data": <base64 float32>} or {"error": "..."}.
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class SubprocessEncoder:
    """Looks like a SentenceTransformer to Retriever, but the model lives in a helper process."""

    def __init__(self, model_name: str) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "about_me.embed_worker", model_name],
            cwd=PROJECT_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.lock = threading.Lock()
        ready = self._read()
        if not ready.get("ready"):
            raise RuntimeError(f"Embedding helper failed to start: {ready}")

    def _read(self) -> dict:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Embedding helper exited (code {self.proc.poll()})")
        return json.loads(line)

    def encode(self, sentences: Sequence[str], normalize_embeddings: bool = True) -> np.ndarray:
        with self.lock:
            assert self.proc.stdin is not None
            self.proc.stdin.write(json.dumps(list(sentences)) + "\n")
            self.proc.stdin.flush()
            reply = self._read()
        if "error" in reply:
            raise RuntimeError(f"Embedding failed: {reply['error']}")
        vectors = np.frombuffer(base64.b64decode(reply["data"]), dtype=np.float32)
        return vectors.reshape(reply["shape"])

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()


def _serve(model_name: str) -> None:
    protocol = sys.stdout
    sys.stdout = sys.stderr  # anything the libraries print must not break the protocol
    from sentence_transformers import SentenceTransformer

    from about_me.retrieval import embed_format

    model = SentenceTransformer(model_name, device="cpu", **embed_format(model_name).load_kwargs)
    protocol.write(json.dumps({"ready": True}) + "\n")
    protocol.flush()
    for line in sys.stdin:
        try:
            texts = json.loads(line)
            vectors = np.asarray(
                model.encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32
            )
            reply = {"shape": list(vectors.shape), "data": base64.b64encode(vectors.tobytes()).decode()}
        except Exception as exc:  # report it to the parent instead of dying
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        protocol.write(json.dumps(reply) + "\n")
        protocol.flush()


if __name__ == "__main__":
    _serve(sys.argv[1])
