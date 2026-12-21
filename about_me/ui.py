"""HTML for the page. Every piece of text from a visitor or the model is escaped here."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Literal

from .knowledge import Section

GITHUB_URL = "https://github.com/rahulbhangale26"
LINKEDIN_URL = "#"  # TODO: add the LinkedIn profile URL
SOURCE_URL = "https://github.com/rahulbhangale26/about-me"

SUGGESTIONS = (
    "What has Rahul built at Crelio Health?",
    "Which payment gateways has he worked with?",
    "Tell me about the real-time chat at Entrata",
    "What does he do as a Technical Lead?",
)

Status = Literal["searching", "writing", "done", "error"]


@dataclass
class Turn:
    question: str
    status: Status = "searching"
    answer: str = ""
    sources: list[Section] = field(default_factory=list)
    error: tuple[str, str] | None = None  # (title, detail)


ROLE_LABELS = {"built": "Built", "contributed": "Contributed", "guided": "Guided"}

_GITHUB = (
    '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M9 19c-4.3 1.4-4.3-2.5-6-3m12 '
    "5v-3.5c0-1 .1-1.4-.5-2 2.8-.3 5.5-1.4 5.5-6a4.6 4.6 0 0 0-1.3-3.2 4.2 4.2 0 0 0-.1-3.2s-1.1-.3-3.5 "
    "1.3a12.3 12.3 0 0 0-6.2 0C6.5 2.8 5.4 3.1 5.4 3.1a4.2 4.2 0 0 0-.1 3.2A4.6 4.6 0 0 0 4 9.5c0 4.6 2.7 "
    '5.7 5.5 6-.6.6-.6 1.2-.5 2V21"></path></svg>'
)
_LINKEDIN = (
    '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" '
    'height="18" rx="3"></rect><path d="M8 10v7M8 7v.01M12 17v-4a2 2 0 0 1 4 0v4M12 10v7"></path></svg>'
)


def _inline(text: str) -> str:
    """Escape, then allow **bold** only."""
    escaped = html.escape(text)
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)


_BULLET = re.compile(r"^[-*•]\s+")
_NUMBER = re.compile(r"^\d+[.)]\s+")


def render_answer(text: str) -> str:
    """Paragraphs plus simple bullet and numbered lists. No other markdown, no raw HTML."""
    parts: list[str] = []
    paragraph: list[str] = []
    items: list[str] = []
    list_tag = ""

    def close_paragraph() -> None:
        if paragraph:
            parts.append(f"<p>{'<br>'.join(_inline(l) for l in paragraph)}</p>")
            paragraph.clear()

    def close_list() -> None:
        nonlocal list_tag
        if items:
            parts.append(f"<{list_tag}>{''.join(f'<li>{_inline(i)}</li>' for i in items)}</{list_tag}>")
            items.clear()
        list_tag = ""

    for raw in text.strip().splitlines():
        line = raw.strip()
        if not line:
            close_paragraph()  # a list stays open across blank lines between its items
            continue
        marker = _BULLET if _BULLET.match(line) else _NUMBER if _NUMBER.match(line) else None
        if marker:
            tag = "ul" if marker is _BULLET else "ol"
            close_paragraph()
            if list_tag and list_tag != tag:
                close_list()
            list_tag = tag
            items.append(marker.sub("", line))
        else:
            close_list()
            paragraph.append(line)
    close_paragraph()
    close_list()
    return "".join(parts)


def render_sources(sources: list[Section]) -> str:
    if not sources:
        return ""
    chips = []
    for section in sources:
        tag = ""
        if section.role:
            tag = f'<span class="role-tag role-{section.role}">{ROLE_LABELS[section.role]}</span>'
        chips.append(
            f'<li class="source-chip" title="{html.escape(section.title)}">'
            f"{html.escape(section.label)}{tag}</li>"
        )
    return (
        '<div class="sources"><span class="section-label">Sources</span>'
        f'<ul class="source-list">{"".join(chips)}</ul></div>'
    )


def _working_card(turn: Turn) -> str:
    if turn.status == "searching":
        label, detail = "Searching the knowledge base…", "Matching your question against each section"
    else:
        count = len(turn.sources)
        noun = "section" if count == 1 else "sections"
        label, detail = "Writing the answer…", f"Found {count} matching {noun} · writing the answer"
    return (
        '<div class="msg-row">'
        '<div class="avatar working-ring" aria-hidden="true"><span>RB</span></div>'
        '<div class="working-ring working-card-ring"><div class="working-card" role="status">'
        f'<span class="working-text">{label}</span>'
        '<div class="working-bar" style="width:92%"></div>'
        '<div class="working-bar" style="width:78%"></div>'
        '<div class="working-bar" style="width:54%"></div>'
        f'<span class="working-detail">{html.escape(detail)}</span>'
        "</div></div></div>"
    )


def _assistant(turn: Turn) -> str:
    if turn.status == "searching" or (turn.status == "writing" and not turn.answer):
        return _working_card(turn)
    avatar_class = "avatar working-ring" if turn.status == "writing" else "avatar"
    if turn.status == "error" and turn.error:
        title, detail = turn.error
        body = (
            f'<div class="error-card" role="alert"><strong>{html.escape(title)}</strong>'
            f"<span>{html.escape(detail)}</span></div>"
        )
    else:
        body = f'<div class="answer">{render_answer(turn.answer)}</div>'
    live = ' aria-live="polite"' if turn.status != "writing" else ""
    return (
        f'<div class="msg-row"><div class="{avatar_class}" aria-hidden="true"><span>RB</span></div>'
        f'<div class="msg-body"{live}>{body}{render_sources(turn.sources)}</div></div>'
    )


def render_conversation(turns: list[Turn]) -> str:
    working = any(t.status in ("searching", "writing") for t in turns)
    line = '<div class="working-line" aria-hidden="true"></div>' if working else '<div class="still-line"></div>'
    if not turns:
        body = (
            '<div class="msg-row"><div class="avatar" aria-hidden="true"><span>RB</span></div>'
            '<div class="msg-body"><div class="answer"><p>Hi! Ask me anything about Rahul’s roles, '
            "projects and skills. Each answer shows the sections it came from.</p></div></div></div>"
        )
    else:
        body = "".join(
            f'<div class="bubble">{html.escape(t.question)}</div>{_assistant(t)}' for t in turns
        )
    return f'{line}<div class="conversation">{body}</div>'


HEADER_HTML = f"""
<header class="site-header"><div class="site-header-inner">
  <div class="identity">
    <div class="monogram" aria-hidden="true">RB</div>
    <div class="identity-text"><span class="name">Rahul Bhangale</span>
    <span class="role">Technical Lead · Pune, India</span></div>
  </div>
  <nav aria-label="Profiles" class="profile-links">
    <a href="{GITHUB_URL}" target="_blank" rel="noopener">{_GITHUB}GitHub</a>
    <a href="{LINKEDIN_URL}" target="_blank" rel="noopener">{_LINKEDIN}LinkedIn</a>
  </nav>
</div></header>
"""

INTRO_HTML = """
<div class="intro">
  <span class="eyebrow">Career Q&amp;A</span>
  <h1>Ask about Rahul’s professional journey</h1>
  <p>Answers come from a public knowledge base of his work since 2014: roles, projects and skills.
  Each answer lists the sections it used, and whether Rahul built, contributed to or guided the work.</p>
</div>
"""

SIDE_HTML = """
<div class="side-card">
  <h2>At a glance</h2>
  <dl>
    <div><dt>Experience</dt><dd>12+ years, since June 2014</dd></div>
    <div><dt>Now</dt><dd>Technical Lead at Crelio Health, leading five engineers</dd></div>
    <div><dt>Main stack</dt><dd>Python, Django, Flask, PHP, React, MySQL, AWS</dd></div>
    <div><dt>Award</dt><dd>Best Mentorship Award, Crelio Health, 2023</dd></div>
  </dl>
</div>
<div class="side-card">
  <h2>Timeline</h2>
  <ol class="timeline">
    <li><span>2022 – now</span><strong>Technical Lead, Crelio Health</strong></li>
    <li><span>2020 – 2022</span><strong>Technical Lead, Entrata India</strong></li>
    <li><span>2018 – 2020</span><strong>Senior Software Engineer, Entrata India</strong></li>
    <li><span>2016 – 2018</span><strong>Software Engineer, Dbig Center System</strong></li>
    <li><span>2014 – 2016</span><strong>Software Engineer, Hummingbird Web Solutions</strong></li>
  </ol>
</div>
<div class="side-note">
  <h2>How it works</h2>
  <p>Your question is matched against sections of the knowledge base. An open model on
  Hugging Face writes the answer from the closest sections only.</p>
</div>
"""

HELPER_HTML = (
    '<span class="helper">Answers use only the public knowledge base and may leave things out. '
    "The resume has the full record.</span>"
)

FOOTER_HTML = f"""
<footer class="site-footer"><div class="site-footer-inner">
  <span>Rahul Bhangale · Runs on Hugging Face Spaces</span>
  <a href="{SOURCE_URL}" target="_blank" rel="noopener">View the source on GitHub</a>
</div></footer>
"""

HEAD_HTML = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600&display=swap">
"""
