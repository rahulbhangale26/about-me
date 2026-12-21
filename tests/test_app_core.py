from types import SimpleNamespace

import numpy as np
import pytest

from about_me.generate import build_messages, format_context, stream_answer
from about_me.knowledge import load_sections, parse_sections
from about_me.retrieval import Match, Retriever
from about_me.ui import Turn, render_answer, render_conversation


@pytest.fixture(scope="module")
def sections():
    return load_sections()


def test_knowledge_base_loads_with_roles(sections):
    titles = {s.title: s for s in sections}
    assert len(sections) >= 25
    assert titles["Crelio Health: Centralised payment system"].role == "built"
    assert titles["Crelio Health: ABDM integration"].role == "guided"
    assert titles["Crelio Health: Requisition form processing with AI"].role == "contributed"
    assert titles["Profile summary"].role is None
    assert all(not s.body.startswith("Role:") for s in sections)


def test_knowledge_base_has_no_private_terms(sections):
    text = " ".join(s.text for s in sections).lower()
    for term in ("fusion", "candidate", "password", "secret"):
        assert term not in text


def test_unknown_role_is_rejected():
    with pytest.raises(ValueError):
        parse_sections("## A thing\nRole: owned\nBody")


def test_label_drops_company_and_dates():
    [section] = parse_sections("## Entrata India: Real-time chat (Software Engineer, from 2016)\nBody")
    assert section.label == "Real-time chat"


class WordEncoder:
    """Bag-of-words stand-in for the embedding model."""

    def __init__(self, vocab):
        self.vocab = vocab

    def encode(self, texts, normalize_embeddings=True):
        rows = []
        for text in texts:
            words = text.lower().split()
            row = np.array([sum(w.startswith(v) for w in words) for v in self.vocab], dtype=float)
            rows.append(row / (np.linalg.norm(row) or 1.0))
        return np.vstack(rows)


def test_retriever_ranks_the_matching_section_first(sections):
    retriever = Retriever(sections, encoder=WordEncoder(["payment", "settlement", "chat", "abdm", "wordpress"]), model_name="test")
    matches = retriever.search("Tell me about payment settlement")
    assert matches[0].section.title.startswith("Crelio Health: Centralised payment")
    assert all(m.score >= matches[0].score - 0.12 for m in matches)


def test_messages_carry_context_roles_and_short_history(sections):
    abdm = next(s for s in sections if "ABDM" in s.title)
    history = [(f"q{i}", f"a{i}") for i in range(5)]
    messages = build_messages("Who built ABDM?", [Match(abdm, 0.9)], history)
    assert "How Rahul took part: A team member built this under Rahul's guidance." in messages[0]["content"]
    assert [m["content"] for m in messages[1:-1]] == ["q3", "a3", "q4", "a4"]
    assert messages[-1] == {"role": "user", "content": "Who built ABDM?"}
    assert "Section: Crelio Health: ABDM integration" in format_context([Match(abdm, 0.9)])


def test_stream_answer_accumulates_tokens():
    def chunk(text):
        return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])

    client = SimpleNamespace(chat_completion=lambda **kwargs: iter([chunk("Hel"), chunk(None), chunk("lo")]))
    assert list(stream_answer(client, "m", [])) == ["Hel", "Hello"]


def test_answer_html_is_escaped():
    out = render_answer('<script>alert(1)</script> **bold**\n\n- one\n- two')
    assert "<script>" not in out
    assert "&lt;script&gt;" in out
    assert "<strong>bold</strong>" in out
    assert "<ul><li>one</li><li>two</li></ul>" in out


def test_conversation_shows_working_state_then_stops(sections):
    payment = next(s for s in sections if s.role == "built")
    turn = Turn(question="<b>hi</b>")
    working = render_conversation([turn])
    assert "working-line" in working and "Searching the knowledge base" in working
    assert "&lt;b&gt;hi&lt;/b&gt;" in working

    turn.status, turn.answer, turn.sources = "done", "Answer text", [payment]
    done = render_conversation([turn])
    assert "working" not in done
    assert "role-built" in done and payment.label in done


def test_error_state_is_shown():
    turn = Turn(question="q", status="error", error=("The model is busy right now", "Try again"))
    out = render_conversation([turn])
    assert 'role="alert"' in out and "The model is busy right now" in out


def test_company_and_role_words_boost_the_ranking(sections):
    flat = WordEncoder(["rahul"])  # every section scores the same, so only the boost decides
    retriever = Retriever(sections, encoder=flat, model_name="test")
    top = retriever.search("What has Rahul built at Crelio Health?", k=2)
    assert {m.section.title for m in top} == {
        "Crelio Health: Centralised payment system",
        "Crelio Health: Codebase documentation",
    }
    guided = retriever.search("Which work has he guided?", k=1)
    assert guided[0].section.role == "guided"


def test_numbered_list_after_a_lead_in_line():
    out = render_answer("He built:\n1. A payment flow\n2. **Docs**")
    assert out == "<p>He built:</p><ol><li>A payment flow</li><li><strong>Docs</strong></li></ol>"


def test_embedding_formats_follow_each_model_card(sections):
    from about_me.retrieval import embed_format

    gemma = embed_format("google/embeddinggemma-2")
    assert gemma.query_prefix == "task: question answering | query: "
    assert gemma.document(sections[0]) == f"title: {sections[0].title} | text: {sections[0].body}"
    assert gemma.load_kwargs == {
        "config_kwargs": {"vision_config": None, "audio_config": None},
        "model_kwargs": {"dtype": "float32"},
    }
    assert embed_format("BAAI/bge-small-en-v1.5").query_prefix.startswith("Represent this sentence")

    class Recorder(WordEncoder):
        def encode(self, texts, normalize_embeddings=True):
            self.seen = list(texts)
            return super().encode(texts, normalize_embeddings)

    recorder = Recorder(["payment"])
    retriever = Retriever(sections, encoder=recorder, model_name="google/embeddinggemma-2")
    assert recorder.seen[0].startswith("title: ")
    retriever.search("payments?")
    assert recorder.seen == ["task: question answering | query: payments?"]


def test_vectors_are_stored_in_sqlite_and_reused(sections, tmp_path):
    from about_me.vector_store import VectorStore

    class CountingEncoder(WordEncoder):
        calls = 0

        def encode(self, texts, normalize_embeddings=True):
            CountingEncoder.calls += 1
            return super().encode(texts, normalize_embeddings)

    db = tmp_path / "embeddings.db"
    vocab = ["payment", "settlement", "chat", "abdm", "wordpress"]
    first = Retriever(sections, encoder=CountingEncoder(vocab), model_name="test", store=VectorStore(db))
    assert not first.reused and CountingEncoder.calls == 1
    assert first.search("payment settlement")[0].section.title == "Crelio Health: Centralised payment system"

    calls_before = CountingEncoder.calls
    second = Retriever(sections, encoder=CountingEncoder(vocab), model_name="test", store=VectorStore(db))
    assert second.reused and CountingEncoder.calls == calls_before  # only the store was read
    assert second.sections == first.sections

    changed = Retriever(sections[:-1], encoder=CountingEncoder(vocab), model_name="test", store=VectorStore(db))
    assert not changed.reused and len(changed.sections) == len(sections) - 1


def test_subprocess_encoder_round_trip(monkeypatch, tmp_path):
    """The helper-process protocol, with a fake sentence_transformers module (no model download)."""
    import textwrap

    from about_me.embed_worker import SubprocessEncoder

    fake = tmp_path / "sentence_transformers.py"
    fake.write_text(textwrap.dedent('''
        import numpy as np
        class SentenceTransformer:
            def __init__(self, *args, **kwargs):
                print("noise on stdout must not break the protocol")
            def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
                return np.array([[len(t), 1.0] for t in texts], dtype=np.float32)
    '''))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    encoder = SubprocessEncoder("fake-model")
    try:
        vectors = encoder.encode(["ab", "abcd"])
        assert vectors.shape == (2, 2) and vectors[1, 0] == 4.0
    finally:
        encoder.close()


def test_numbered_list_with_blank_lines_between_items():
    out = render_answer("He built:\n\n1. **Docs**: a site.\n\n2. **Payments**: one flow.\n\nThat is all.")
    assert out == (
        "<p>He built:</p><ol><li><strong>Docs</strong>: a site.</li>"
        "<li><strong>Payments</strong>: one flow.</li></ol><p>That is all.</p>"
    )


def test_zerogpu_limit_errors_get_a_clear_message(monkeypatch):
    import sys
    import types

    # Import app without loading any model: stub the heavy start-up pieces.
    monkeypatch.setenv("LLM_BACKEND", "api")
    fake_encoder = types.SimpleNamespace(encode=lambda texts, normalize_embeddings=True: __import__("numpy").ones((len(texts), 2)))
    monkeypatch.setattr("about_me.embed_worker.SubprocessEncoder", lambda name: fake_encoder)
    monkeypatch.setenv("EMBEDDINGS_DB", ":memory:")
    sys.modules.pop("app", None)
    import app

    class ZeroGPUQuotaExceeded(Exception):
        pass

    title, _ = app._error_for(ZeroGPUQuotaExceeded("You have exceeded your ZeroGPU runs limit"))
    assert title == "Today's free GPU time has run out"
    assert app._error_for(RuntimeError("boom"))[0] == "Something went wrong"
