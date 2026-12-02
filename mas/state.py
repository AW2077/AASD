"""Współdzielony stan grafu: pola z uprawnień ról GAIA (raport B, rozdział 2.2)."""

import operator
from enum import Enum
from typing import Annotated

from pydantic import BaseModel, Field

from mas.messages import ACLMessage

MIN_HELP_LEVEL = 1
MAX_HELP_LEVEL = 3
MAX_REJECTIONS = 3
MAX_HINT_REPEATS = 2


class AttemptStatus(str, Enum):
    NEW_ISSUE = "new_issue"
    SAME_ISSUE = "same_issue"
    UNCLEAR = "unclear"
    SOLVED = "solved"


class SessionHistory(BaseModel):
    attempts: list[str] = Field(default_factory=list)
    hints_given: list[str] = Field(default_factory=list)


class GraphState(BaseModel):
    session_id: str
    task: str = Field(min_length=1)
    recognized_text: str | None = None  # OCR, jeszcze nieużywane

    attempt: str | None = None
    next_hint_requested: bool = False
    clarification: str | None = None
    attempt_status: AttemptStatus | None = None
    diagnosis: str | None = None

    help_level: int = Field(default=MIN_HELP_LEVEL, ge=MIN_HELP_LEVEL, le=MAX_HELP_LEVEL)
    hint_draft: str | None = None
    approved_hint: str | None = None
    review_notes: str | None = None
    rejection_count: int = Field(default=0, ge=0, le=MAX_REJECTIONS)
    hint_repeat_count: int = Field(default=0, ge=0, le=MAX_HINT_REPEATS)

    session_history: SessionHistory = Field(default_factory=SessionHistory)
    error: str | None = None
    summary: str | None = None

    output_to_student: str = ""
    # Reduktor operator.add dopisuje komunikaty, tworząc log komunikacji.
    messages: Annotated[list[ACLMessage], operator.add] = Field(default_factory=list)
