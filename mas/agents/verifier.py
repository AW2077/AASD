"""VerifierAgent (Weryfikator). ZAŚLEPKA: reguły zamiast porównania z materiałami."""

from mas.messages import TUTOR, VERIFIER, Performative, Protocol, acl
from mas.state import MAX_REJECTIONS, GraphState


def _should_reject(state: GraphState) -> bool:
    attempt = (state.attempt or "").lower()
    if "zawsze odrzuć" in attempt:
        return True
    return "odrzuć" in attempt and state.rejection_count == 0


def verify_hint(state: GraphState) -> dict:
    """Zadanie choreografii: Sprawdź wskazówkę (FIPA Propose)."""

    def message(performative, sender, receiver, action, **content):
        return acl(state, performative, sender, receiver, action, Protocol.PROPOSE, **content)

    proposal = message(Performative.PROPOSE, TUTOR, VERIFIER, "VerificationRequest",
                       hint_draft=state.hint_draft, help_level=state.help_level)

    if not _should_reject(state):
        return {
            "approved_hint": state.hint_draft,
            "review_notes": None,
            "messages": [
                proposal,
                message(Performative.ACCEPT_PROPOSAL, VERIFIER, TUTOR, "ApproveHint"),
                message(Performative.INFORM, VERIFIER, TUTOR, "VerificationResponse",
                        hint=state.hint_draft),
            ],
        }

    count = state.rejection_count + 1
    notes = "Uwaga testowa: wskazówka zdradza za dużo."
    if count >= MAX_REJECTIONS:
        error = "Nie udało się przygotować bezpiecznej wskazówki (limit odrzuceń)."
        reply = message(Performative.FAILURE, VERIFIER, TUTOR, "ReviewEscalation", reason=error)
    else:
        error = None
        reply = message(Performative.REJECT_PROPOSAL, VERIFIER, TUTOR,
                        "RejectHintWithFeedback", review_notes=notes)
    return {
        "rejection_count": count,
        "review_notes": notes,
        "error": error,
        "messages": [proposal, reply],
    }


def route_verification(state: GraphState) -> str:
    """Bramka: Zatwierdzono?"""
    if state.approved_hint:
        return "zatwierdzono"
    if state.rejection_count >= MAX_REJECTIONS:
        return "limit odrzuceń"
    return "niezatwierdzono"
