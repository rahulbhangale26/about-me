"""Career Q&A: ask questions about Rahul Bhangale's professional journey.

Retrieval runs on an open embedding model in this process. Answers come from an open chat model:
- LLM_BACKEND=local (default on a Space): a small model runs in the app, on ZeroGPU.
- LLM_BACKEND=api (default elsewhere): a model on Hugging Face Inference Providers. It needs a token:
  HF_TOKEN, or the one saved by `hf auth login`.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from huggingface_hub import InferenceClient, get_token

from about_me import local_llm
from about_me.generate import DEFAULT_CHAT_MODEL, build_messages, stream_answer
from about_me.knowledge import load_sections
from about_me.retrieval import DEFAULT_EMBED_MODEL, Retriever
from about_me.embed_worker import SubprocessEncoder
from about_me.vector_store import VectorStore
from about_me.theme import light_theme
from about_me.ui import (
    FOOTER_HTML,
    HEAD_HTML,
    HEADER_HTML,
    HELPER_HTML,
    INTRO_HTML,
    SIDE_HTML,
    SUGGESTIONS,
    Turn,
    render_conversation,
)

load_dotenv()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("about-me")

# On a Hugging Face Space (SPACE_ID is set) the model runs in the app on ZeroGPU. Elsewhere the default
# is the Inference Providers API, so no chat model is downloaded to the machine.
LLM_BACKEND = os.getenv("LLM_BACKEND", "local" if os.getenv("SPACE_ID") else "api").lower()
CHAT_MODEL = os.getenv(
    "HF_MODEL", local_llm.DEFAULT_LOCAL_MODEL if LLM_BACKEND == "local" else DEFAULT_CHAT_MODEL
)
EMBED_MODEL = os.getenv("EMBED_MODEL", DEFAULT_EMBED_MODEL)
# HF_TOKEN if set, else the token saved by `hf auth login`. Only the api backend needs one.
HF_TOKEN = get_token()
MAX_QUESTION_CHARS = 500
CSS_PATH = Path(__file__).parent / "static" / "theme.css"

# The design is light only. Gradio adds a "dark" class to <body> when the browser prefers dark,
# so take it off and keep it off.
KEEP_LIGHT_JS = """
() => {
  const keepLight = () => document.body.classList.remove("dark");
  keepLight();
  new MutationObserver(keepLight).observe(document.body, { attributes: true, attributeFilter: ["class"] });
}
"""


# Embeddings live in a small SQLite file (sqlite-vec). It is rebuilt only when the knowledge base
# or the embedding model changes. A Space's disk is wiped on restart, so there it is rebuilt then.
EMBEDDINGS_DB = os.getenv("EMBEDDINGS_DB", str(Path(__file__).parent / "data" / "embeddings.db"))
# The embedding model runs in a helper process: PyTorch work in this process breaks ZeroGPU's workers.
retriever = Retriever(
    load_sections(),
    encoder=SubprocessEncoder(EMBED_MODEL),
    model_name=EMBED_MODEL,
    store=VectorStore(EMBEDDINGS_DB),
)
log.info("Embeddings %s %s", "reused from" if retriever.reused else "stored in", EMBEDDINGS_DB)
client = None
if LLM_BACKEND == "local":
    local_llm.load(CHAT_MODEL)
elif HF_TOKEN:
    client = InferenceClient(token=HF_TOKEN)
log.info("Answers from %s (%s backend), embeddings from %s", CHAT_MODEL, LLM_BACKEND, EMBED_MODEL)


def _answer_stream(messages):
    if LLM_BACKEND == "local":
        return local_llm.stream_local_answer(messages)
    return stream_answer(client, CHAT_MODEL, messages)


def _error_for(exc: Exception) -> tuple[str, str]:
    text = f"{type(exc).__name__} {exc}".lower()
    if "quota" in text or "limit" in text:  # e.g. ZeroGPUQuotaExceeded: "exceeded your ZeroGPU runs limit"
        return (
            "Today's free GPU time has run out",
            "This app runs on shared ZeroGPU GPUs with a daily limit per visitor. Try again later, "
            "or sign in to Hugging Face and open the app from its Space page for more time.",
        )
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (429, 503):
        return ("The model is busy right now", "Free Hugging Face models can queue. Try again in a minute.")
    if status in (401, 403):
        return ("The model could not be reached", "The Hugging Face token was refused. Sign in again with `hf auth login`.")
    return ("Something went wrong", "The answer could not be written. Try again in a moment.")


def respond(question: str, turns: list[Turn]):
    """Yields (turns, conversation html, textbox value, ask button) as the answer is found and written."""
    question = (question or "").strip()[:MAX_QUESTION_CHARS]
    if not question:
        yield turns, render_conversation(turns), "", gr.update()
        return
    busy = gr.update(interactive=False)
    history = [(t.question, t.answer) for t in turns if t.status == "done"]
    turn = Turn(question=question)
    turns = turns + [turn]
    yield turns, render_conversation(turns), "", busy

    matches = retriever.search(question)
    turn.sources = [m.section for m in matches]
    turn.status = "writing"
    yield turns, render_conversation(turns), "", busy

    if LLM_BACKEND != "local" and client is None:
        turn.status = "error"
        turn.error = ("The model is not set up", "Sign in with `hf auth login` (or set HF_TOKEN) so answers can be written. The closest sections are below.")
        yield turns, render_conversation(turns), "", gr.update(interactive=True)
        return

    try:
        for partial in _answer_stream(build_messages(question, matches, history)):
            turn.answer = partial
            yield turns, render_conversation(turns), "", busy
        if not turn.answer.strip():
            raise RuntimeError("The model returned an empty answer")
        turn.status = "done"
    except Exception as exc:  # shown to the visitor as a friendly error card
        log.exception("Answer failed")
        turn.status = "error"
        turn.error = _error_for(exc)
    yield turns, render_conversation(turns), "", gr.update(interactive=True)


def _ask_suggestion(text: str):
    def handler(turns: list[Turn]):
        yield from respond(text, turns)

    return handler


with gr.Blocks(title="Ask about Rahul Bhangale's career") as demo:
    turns_state = gr.State([])
    gr.HTML(HEADER_HTML, elem_id="header-slot")
    with gr.Column(elem_id="page"):
        gr.HTML(INTRO_HTML)
        with gr.Row(elem_id="layout", equal_height=False):
            with gr.Column(scale=3, min_width=320, elem_id="chat-card"):
                conversation = gr.HTML(render_conversation([]), elem_id="conversation-slot")
                with gr.Column(elem_id="suggestions"):
                    gr.HTML('<span class="suggest-label">Try asking</span>')
                    with gr.Row(elem_id="chips"):
                        chips = [gr.Button(q, elem_classes="chip", size="sm") for q in SUGGESTIONS]
                with gr.Column(elem_id="composer"):
                    with gr.Row(elem_id="composer-row", equal_height=True):
                        question_box = gr.Textbox(
                            label="Your question",
                            placeholder="Ask about roles, projects or skills",
                            max_length=MAX_QUESTION_CHARS,
                            lines=1,
                            max_lines=3,
                            scale=1,
                            elem_id="question",
                        )
                        ask = gr.Button("Ask", variant="primary", scale=0, elem_id="ask")
                    gr.HTML(HELPER_HTML)
            with gr.Column(scale=1, min_width=280, elem_id="side"):
                gr.HTML(SIDE_HTML)
    gr.HTML(FOOTER_HTML, elem_id="footer-slot")

    outputs = [turns_state, conversation, question_box, ask]
    events = dict(fn=respond, outputs=outputs, show_progress="hidden")
    ask.click(inputs=[question_box, turns_state], **events)
    question_box.submit(inputs=[question_box, turns_state], **events)
    for chip, suggestion in zip(chips, SUGGESTIONS):
        chip.click(fn=_ask_suggestion(suggestion), inputs=[turns_state], outputs=outputs, show_progress="hidden")


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch(
        theme=light_theme(),
        css_paths=[CSS_PATH],
        head=HEAD_HTML,
        js=KEEP_LIGHT_JS,
        footer_links=[],
    )
