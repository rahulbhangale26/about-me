"""Load the public knowledge base and split it into sections for retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

KNOWLEDGE_BASE = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.md"

# How Rahul took part in a piece of work. Kept distinct on purpose:
# built = he did it himself, contributed = with a team, guided = someone else did it under his lead.
ROLES = ("built", "contributed", "guided")

_HEADING = re.compile(r"^## (.+)$")
_ROLE = re.compile(r"^Role:\s*(\w+)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Section:
    title: str
    body: str
    role: str | None = None

    @property
    def label(self) -> str:
        """Short name for a source chip: no company prefix, no date in brackets."""
        name = self.title.split(": ", 1)[-1]
        return re.sub(r"\s*\([^)]*\)\s*$", "", name).strip()

    @property
    def text(self) -> str:
        """What gets embedded and shown to the model."""
        return f"{self.title}\n{self.body}"

    @property
    def company(self) -> str | None:
        """'Crelio Health' for 'Crelio Health: Logistics application'; None for general sections."""
        return self.title.split(": ", 1)[0] if ": " in self.title else None


def parse_sections(markdown: str) -> list[Section]:
    """Split markdown on `## ` headings. Text before the first heading is ignored."""
    sections: list[Section] = []
    title: str | None = None
    role: str | None = None
    lines: list[str] = []

    def flush() -> None:
        if title is not None:
            body = "\n".join(lines).strip()
            if body:
                sections.append(Section(title=title, body=body, role=role))

    for line in markdown.splitlines():
        heading = _HEADING.match(line)
        if heading:
            flush()
            title, role, lines = heading.group(1).strip(), None, []
            continue
        if title is None:
            continue
        role_line = _ROLE.match(line)
        if role_line and not lines:
            value = role_line.group(1).lower()
            if value not in ROLES:
                raise ValueError(f"Unknown role {value!r} in section {title!r}")
            role = value
            continue
        lines.append(line)
    flush()
    return sections


def load_sections(path: Path = KNOWLEDGE_BASE) -> list[Section]:
    return parse_sections(path.read_text(encoding="utf-8"))
