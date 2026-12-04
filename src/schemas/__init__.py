from src.schemas.fipa_acl import ACLMessage, AgentName, Performative, Protocol, acl
from src.schemas.outputs import (
    AttemptStatus,
    Citation,
    DiagnosisResult,
    DocType,
    HelpLevel,
    HintDraft,
    SessionSummary,
    TaskMatch,
    VerificationResult,
)
from src.schemas.state import GraphState, HistoryEntry

# Typy zapisywane w checkpointach – przekaż do
# JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES) przy tworzeniu SqliteSaver.
CHECKPOINT_TYPES: list[tuple[str, str]] = [
    (cls.__module__, cls.__name__)
    for cls in (
        ACLMessage,
        AgentName,
        Performative,
        Protocol,
        Citation,
        DiagnosisResult,
        HintDraft,
        VerificationResult,
        SessionSummary,
        HistoryEntry,
    )
]

__all__ = [
    "CHECKPOINT_TYPES",
    "ACLMessage",
    "AgentName",
    "AttemptStatus",
    "Citation",
    "DiagnosisResult",
    "DocType",
    "GraphState",
    "HelpLevel",
    "HintDraft",
    "HistoryEntry",
    "Performative",
    "Protocol",
    "SessionSummary",
    "TaskMatch",
    "VerificationResult",
    "acl",
]
