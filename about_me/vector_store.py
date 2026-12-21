"""Embeddings stored in SQLite with the sqlite-vec extension: one small file, queried with SQL."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Sequence

import numpy as np
import sqlite_vec

from .knowledge import Section


class VectorStore:
    """Sections and their vectors in one SQLite database.

    `fingerprint` names what the vectors were made from (embedding model, prompts and knowledge base
    text). When it still matches, the stored vectors are reused and nothing is embedded again.
    """

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # Gradio answers in worker threads; one connection shared behind a lock.
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.enable_load_extension(True)
        sqlite_vec.load(self.db)
        self.db.enable_load_extension(False)
        self.lock = threading.Lock()
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")

    def fingerprint(self) -> str | None:
        with self.lock:
            row = self.db.execute("SELECT value FROM meta WHERE key = 'fingerprint'").fetchone()
        return row[0] if row else None

    def rebuild(self, sections: Sequence[Section], vectors: np.ndarray, fingerprint: str) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(sections) != len(vectors):
            raise ValueError("One vector is needed per section")
        with self.lock, self.db:
            self.db.execute("DROP TABLE IF EXISTS sections")
            self.db.execute("DROP TABLE IF EXISTS section_vectors")
            self.db.execute(
                "CREATE TABLE sections (id INTEGER PRIMARY KEY, title TEXT NOT NULL, role TEXT, body TEXT NOT NULL)"
            )
            self.db.execute(
                f"CREATE VIRTUAL TABLE section_vectors USING vec0(embedding float[{vectors.shape[1]}] distance_metric=cosine)"
            )
            for i, (section, vector) in enumerate(zip(sections, vectors)):
                self.db.execute(
                    "INSERT INTO sections (id, title, role, body) VALUES (?, ?, ?, ?)",
                    (i, section.title, section.role, section.body),
                )
                self.db.execute(
                    "INSERT INTO section_vectors (rowid, embedding) VALUES (?, ?)", (i, vector.tobytes())
                )
            self.db.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('fingerprint', ?)", (fingerprint,)
            )

    def sections(self) -> list[Section]:
        with self.lock:
            rows = self.db.execute("SELECT title, body, role FROM sections ORDER BY id").fetchall()
        return [Section(title=title, body=body, role=role) for title, body, role in rows]

    def similarities(self, vector: np.ndarray, k: int) -> dict[int, float]:
        """Cosine similarity of the k nearest sections, by section id."""
        query = np.asarray(vector, dtype=np.float32).tobytes()
        with self.lock:
            rows = self.db.execute(
                "SELECT rowid, distance FROM section_vectors WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                (query, k),
            ).fetchall()
        # Cosine distance is undefined (NULL) for an all-zero vector: count that as no similarity.
        return {int(rowid): 0.0 if distance is None else 1.0 - float(distance) for rowid, distance in rows}
