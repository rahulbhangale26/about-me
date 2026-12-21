"""Build the prompt, and stream answers from Hugging Face Inference Providers."""

from __future__ import annotations

from typing import Iterable, Iterator, Sequence

from .retrieval import Match

DEFAULT_CHAT_MODEL = "Qwen/Qwen2.5-7B-Instruct"

SYSTEM_PROMPT = """You answer visitors' questions about the career of Rahul Bhangale, a Technical Lead in Pune, India.

Rules:
1. Use only the facts in the sections below. Do not add anything else. If the sections do not answer the question, say: "I don't have that in Rahul's knowledge base. His resume or LinkedIn may help."
2. Each section says how Rahul took part. Repeat it exactly:
   - "Rahul built this himself" means he did the work.
   - "Rahul contributed as part of a team" means he worked on it with others. Do not say he built it.
   - "A team member built this under Rahul's guidance" means he did not build it. Say he guided it.
3. Write about Rahul in the third person. Keep it short: at most 5 sentences, or a list of at most 5 short items.
   No introduction or filler such as "significantly" or "key components"; start with the answer.
4. Keep each fact with its own section. Do not move technologies, dates or results from one section to another.
5. Only answer questions about Rahul's work, skills and career.

Example of rule 2, for a made-up section marked "A team member built this under Rahul's guidance":
Question: Did Rahul build Project X?
Answer: No. A team member built Project X under Rahul's guidance."""

ROLE_SENTENCES = {
    "built": "Rahul built this himself.",
    "contributed": "Rahul contributed as part of a team.",
    "guided": "A team member built this under Rahul's guidance.",
}

MAX_HISTORY_TURNS = 2


def format_context(matches: Sequence[Match]) -> str:
    blocks = []
    for match in matches:
        lines = [f"Section: {match.section.title}"]
        if match.section.role:
            lines.append(f"How Rahul took part: {ROLE_SENTENCES[match.section.role]}")
        lines.append(match.section.body)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_messages(
    question: str,
    matches: Sequence[Match],
    history: Iterable[tuple[str, str]] = (),
) -> list[dict[str, str]]:
    """history: earlier (question, answer) pairs, oldest first."""
    messages = [
        {
            "role": "system",
            "content": f"{SYSTEM_PROMPT}\n\nSections:\n\n{format_context(matches)}",
        }
    ]
    for past_question, past_answer in list(history)[-MAX_HISTORY_TURNS:]:
        messages.append({"role": "user", "content": past_question})
        messages.append({"role": "assistant", "content": past_answer})
    messages.append({"role": "user", "content": question})
    return messages


def stream_answer(client, model: str, messages: list[dict[str, str]]) -> Iterator[str]:
    """Yield the answer so far, growing as tokens arrive. `client` is a huggingface_hub InferenceClient."""
    answer = ""
    for chunk in client.chat_completion(
        messages=messages, model=model, max_tokens=220, temperature=0.2, stream=True
    ):
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content or ""
        if delta:
            answer += delta
            yield answer
