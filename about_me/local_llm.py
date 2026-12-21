"""Run a small open chat model in the app itself: on the CPU, on a ZeroGPU GPU, or on Apple silicon.

On a ZeroGPU Space, a GPU is attached only while a function decorated with @spaces.GPU runs.
With DEVICE=cpu the app never asks for that GPU and runs the model on the Space's own CPU.
"""

from __future__ import annotations

import os
from threading import Thread
from typing import Iterator

import spaces  # must be imported before torch on ZeroGPU
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

DEFAULT_LOCAL_MODEL = "Qwen/Qwen3-4B-Instruct-2507"  # 8.04 GB, about 9 GB of GPU memory; Apache 2.0
MAX_NEW_TOKENS = 220  # about 150 words: answers stay short and GPU time low
# GPU seconds reserved per answer. Visitors have a small daily ZeroGPU quota (2 minutes when not
# signed in), so a short reservation lets each visitor ask more questions. A 4B model needs only a few.
GPU_SECONDS = 20


def pick_device() -> str:
    if os.getenv("DEVICE"):
        return os.environ["DEVICE"]
    if os.getenv("SPACES_ZERO_GPU") or torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class LocalModel:
    def __init__(self, model_name: str = DEFAULT_LOCAL_MODEL, device: str | None = None) -> None:
        self.device = device or pick_device()
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        if self.device == "cpu":
            torch.set_num_threads(os.cpu_count() or 1)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # On ZeroGPU, moving to "cuda" here is deferred until a @spaces.GPU call starts.
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(self.device)
        self.model.eval()


_model: LocalModel | None = None


def load(model_name: str = DEFAULT_LOCAL_MODEL) -> LocalModel:
    """Load once at start-up (ZeroGPU needs the model placed before any GPU call)."""
    global _model
    if _model is None:
        _model = LocalModel(model_name)
    return _model


def stream_local_answer(messages: list[dict[str, str]]) -> Iterator[str]:
    """Yield the answer so far, growing as tokens arrive. Asks ZeroGPU for a GPU only when on "cuda"."""
    if _model is None:
        raise RuntimeError("Call local_llm.load() at start-up")
    if _model.device == "cuda":
        return _stream_on_gpu(messages)
    return _stream(messages)


def _stream(messages: list[dict[str, str]]) -> Iterator[str]:
    tokenizer, model = _model.tokenizer, _model.model
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    thread = Thread(
        target=model.generate,
        kwargs=dict(**inputs, streamer=streamer, max_new_tokens=MAX_NEW_TOKENS, do_sample=False),
    )
    thread.start()
    answer = ""
    for text in streamer:
        answer += text
        if answer.strip():
            yield answer
    thread.join()


_stream_on_gpu = spaces.GPU(duration=GPU_SECONDS)(_stream)
