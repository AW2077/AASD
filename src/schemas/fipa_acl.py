"""Koperta komunikatu wzorowana na FIPA ACL.

Każda wymiana między agentami jest zapisywana jako ``ACLMessage`` w polu
``GraphState.acl_log`` (reduktor ``operator.add``), co daje pełny log
komunikacji do pokazania na obronie.
"""

from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue

if TYPE_CHECKING:
    from src.schemas.state import GraphState


class Performative(StrEnum):
    """Akty komunikacyjne używane w protokołach (rozdział 4 raportu)."""

    REQUEST = "request"
    INFORM = "inform"
    QUERY_REF = "query-ref"
    PROPOSE = "propose"
    ACCEPT_PROPOSAL = "accept-proposal"
    REJECT_PROPOSAL = "reject-proposal"
    FAILURE = "failure"


class Protocol(StrEnum):
    """Protokoły interakcji FIPA używane w systemie (rozdział 4.2 raportu)."""

    REQUEST = "fipa-request"
    QUERY = "fipa-query"
    PROPOSE = "fipa-propose"


class AgentName(StrEnum):
    """Uczestnicy komunikacji (role GAIA + student po stronie interfejsu)."""

    STUDENT = "Student"
    INTERFACE = "InterfaceAgent"
    COORDINATOR = "SessionCoordinatorAgent"
    DIAGNOSIS = "DiagnosisAgent"
    TUTOR = "TutorAgent"
    VERIFIER = "VerifierAgent"
    KNOWLEDGE_BASE = "KnowledgeBaseAgent"


class ACLMessage(BaseModel):
    """Pojedynczy komunikat FIPA ACL. Niemutowalny – log jest tylko dopisywany."""

    model_config = ConfigDict(frozen=True)

    performative: Performative
    sender: AgentName
    receiver: AgentName
    protocol: Protocol = Protocol.REQUEST
    conversation_id: str = Field(description="Identyfikator rozmowy; zwykle session_id.")
    content: dict[str, JsonValue] | str = Field(default_factory=dict)
    message_id: str = Field(default_factory=lambda: uuid4().hex)
    in_reply_to: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def reply(
        self,
        performative: Performative,
        content: dict[str, JsonValue] | str | None = None,
    ) -> "ACLMessage":
        """Odpowiedź w tej samej rozmowie, z zamienionym nadawcą i odbiorcą."""
        return ACLMessage(
            performative=performative,
            sender=self.receiver,
            receiver=self.sender,
            protocol=self.protocol,
            conversation_id=self.conversation_id,
            content=content if content is not None else {},
            in_reply_to=self.message_id,
        )

    def __str__(self) -> str:
        return (
            f"({self.performative.value} :sender {self.sender.value} "
            f":receiver {self.receiver.value}\n"
            f"  :protocol {self.protocol.value} :conversation-id {self.conversation_id}\n"
            f"  :content {self.content})"
        )


def acl(
    state: "GraphState",
    performative: Performative,
    sender: AgentName,
    receiver: AgentName,
    action: str,
    protocol: Protocol = Protocol.REQUEST,
    **content: JsonValue,
) -> ACLMessage:
    """Buduje komunikat FIPA ACL w ramach bieżącej sesji z GraphState."""
    return ACLMessage(
        performative=performative,
        sender=sender,
        receiver=receiver,
        protocol=protocol,
        conversation_id=state["session_id"],
        content={"action": action, **content},
    )
