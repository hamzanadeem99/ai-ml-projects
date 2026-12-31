"""Thumbs up/down feedback from the chat page.

Each rating is appended to a JSONL file (one object per line) so it survives restarts and is easy to
review, and a short event goes to the logs. The comment text goes only to the file, never the logs,
and the question and answer are stored only when the operator has enabled LOG_QUESTIONS, because
they can contain personal data.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class FeedbackStore:
    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.Lock()

    def record(
        self,
        *,
        request_id: str,
        rating: str,
        principal: str,
        comment: str = "",
        question: str | None = None,
        answer: str | None = None,
    ) -> None:
        entry: dict[str, str] = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "request_id": request_id,
            "rating": rating,
            "principal": principal,
        }
        for name, value in (("comment", comment), ("question", question), ("answer", answer)):
            if value:
                entry[name] = value
        logger.info(
            "rag.feedback",
            extra={
                "fields": {
                    "request_id": request_id,
                    "rating": rating,
                    "principal": principal,
                    "has_comment": bool(comment),
                }
            },
        )
        if self.path is None:
            return
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
