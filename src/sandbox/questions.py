"""Configured question sequence shared by adaptive and ATR conversations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import yaml

from sandbox.catalog import REPO_ROOT, load_config


@dataclass(frozen=True)
class Question:
    id: str
    topic: str
    text: str
    tier: str


@dataclass
class QuestionBank:
    questions: list[Question]
    asked_ids: set[str] = field(default_factory=set)

    @classmethod
    def load(cls, category: str) -> "QuestionBank":
        path = REPO_ROOT / load_config(category)["questions_path"]
        data: dict[str, Any] = yaml.safe_load(path.read_text())
        questions = [
            Question(str(item["id"]), str(item["topic"]), str(item["text"]), tier)
            for key, tier in (("openers", "opener"), ("followups", "followup"))
            for item in data[key]
        ]
        return cls(questions=questions)

    def next_in_order(self) -> Question | None:
        remaining = self.remaining()
        if not remaining:
            return None
        selected = remaining[0]
        self.asked_ids.add(selected.id)
        return selected

    def remaining(self) -> list[Question]:
        return [question for question in self.questions if question.id not in self.asked_ids]

    def take(self, question_id: str) -> Question:
        """Mark a specific unasked question as asked (adaptive question choice)."""
        question = next(
            (question for question in self.remaining() if question.id == question_id), None
        )
        if question is None:
            raise ValueError(f"question {question_id!r} is unknown or already asked")
        self.asked_ids.add(question.id)
        return question
