"""Współdzielony stan grafu LangGraph (pola z ról GAIA).

``total=False`` – węzły zwracają tylko zmienione pola. Pola z reduktorem
``operator.add`` (``acl_log``, ``session_history``) są dopisywane, nie nadpisywane,
więc węzeł zwraca wyłącznie nowe elementy listy.
"""

import operator
from datetime import UTC, datetime
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field

from src.schemas.fipa_acl import ACLMessage
from src.schemas.outputs import AttemptStatus, Citation, DiagnosisResult, HelpLevel, HintDraft, SessionSummary


class HistoryEntry(BaseModel):
    """Jeden obieg próba → diagnoza → wskazówka w historii sesji (WF-8)."""

    attempt: str
    attempt_status: AttemptStatus
    help_level: HelpLevel | None = None
    hint: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class GraphState(TypedDict, total=False):
    # Sesja
    session_id: str
    course_id: str | None
    task: str
    summary: SessionSummary | None

    # Wejście (InterfaceAgent, WF-1)
    image_bytes: bytes | None
    image_mime_type: str | None
    recognized_text: str | None
    attempt: str

    # Diagnoza (DiagnosisAgent, WF-2, WF-3)
    attempt_status: AttemptStatus
    diagnosis: DiagnosisResult | None
    has_reference: bool

    # Wskazówki (SessionCoordinatorAgent / TutorAgent / VerifierAgent, WF-4 – WF-7, WF-10)
    help_level: HelpLevel
    hint_draft: HintDraft | None
    approved_hint: HintDraft | None
    review_notes: str | None
    # fragmenty użyte przez Doradcę w tej turze
    hint_chunks: list[dict] | None
    rejected_chunk_ids: list[str]
    rejection_count: int
    hint_repeat_count: int
    next_hint_request: bool
    clarification: str | None

    # Log i historia (dopisywane)
    session_history: Annotated[list[HistoryEntry], operator.add]
    acl_log: Annotated[list[ACLMessage], operator.add]

    error: str | None
