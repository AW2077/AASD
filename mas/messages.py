"""Koperta komunikatu wzorowana na FIPA ACL (raport B, rozdział 4)."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

INTERFACE = "InterfaceAgent"
COORDINATOR = "SessionCoordinatorAgent"
DIAGNOSIS = "DiagnosisAgent"
TUTOR = "TutorAgent"
VERIFIER = "VerifierAgent"


class Performative(str, Enum):
    REQUEST = "request"
    INFORM = "inform"
    QUERY_REF = "query-ref"
    PROPOSE = "propose"
    ACCEPT_PROPOSAL = "accept-proposal"
    REJECT_PROPOSAL = "reject-proposal"
    FAILURE = "failure"


class Protocol(str, Enum):
    REQUEST = "fipa-request"
    QUERY = "fipa-query"
    PROPOSE = "fipa-propose"


class ACLMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    performative: Performative
    sender: str
    receiver: str
    protocol: Protocol = Protocol.REQUEST
    conversation_id: str
    content: dict[str, Any] = Field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"({self.performative.value} :sender {self.sender} :receiver {self.receiver}\n"
            f"  :protocol {self.protocol.value} :conversation-id {self.conversation_id}\n"
            f"  :content {self.content})"
        )


def acl(
    state,
    performative: Performative,
    sender: str,
    receiver: str,
    action: str,
    protocol: Protocol = Protocol.REQUEST,
    **content,
) -> ACLMessage:
    """Buduje komunikat w konwersacji bieżącej sesji."""
    return ACLMessage(
        performative=performative,
        sender=sender,
        receiver=receiver,
        protocol=protocol,
        conversation_id=state.session_id,
        content={"action": action, **content},
    )
