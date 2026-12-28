"""Graf LangGraph łączący agentów w przebieg jednej tury sesji.

Jedno wywołanie `invoke` obsługuje jedną próbę studenta lub prośbę o dalszą pomoc.
Stan między turami przechowuje checkpointer (`thread_id` = `session_id`).
"""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.agents.coordinator import (
    count_rejection,
    deliver_error,
    deliver_hint,
    deliver_summary,
    plan_hint,
    route_diagnosis,
    route_request,
    route_result,
)
from src.agents.diagnosis import clarify_node, diagnosis_node
from src.agents.interface import interface_node
from src.agents.tutor import forward_hint, summary_node, tutor_node
from src.agents.verifier import route_verification, verifier_node
from src.schemas.state import GraphState


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """Buduje i kompiluje graf sesji."""
    builder = StateGraph(GraphState)

    builder.add_node("interface", interface_node)
    builder.add_node("diagnosis", diagnosis_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_hint", plan_hint)
    builder.add_node("tutor", tutor_node)
    builder.add_node("verifier", verifier_node)
    builder.add_node("count_rejection", count_rejection)
    builder.add_node("forward_hint", forward_hint)
    builder.add_node("deliver_hint", deliver_hint)
    builder.add_node("summarize", summary_node)
    builder.add_node("deliver_summary", deliver_summary)
    builder.add_node("deliver_error", deliver_error)

    builder.add_edge(START, "interface")
    # błąd Pośrednika jest już zapisany w jego własnym komunikacie FAILURE
    builder.add_conditional_edges(
        "interface",
        route_request,
        {"error": END, "next_hint": "plan_hint", "attempt": "diagnosis"},
    )
    builder.add_conditional_edges(
        "diagnosis",
        route_diagnosis,
        {"error": "deliver_error", "clarify": "clarify", "solved": "summarize", "hint": "plan_hint"},
    )
    builder.add_edge("clarify", "diagnosis")

    # wskazówka: Doradca <-> Weryfikator
    builder.add_conditional_edges("plan_hint", route_result, {"error": "deliver_error", "ok": "tutor"})
    builder.add_conditional_edges("tutor", route_result, {"error": "deliver_error", "ok": "verifier"})
    builder.add_conditional_edges(
        "verifier",
        route_verification,
        {"error": "deliver_error", "approved": "forward_hint", "rejected": "count_rejection"},
    )
    builder.add_conditional_edges("count_rejection", route_result, {"error": "deliver_error", "ok": "tutor"})
    builder.add_edge("forward_hint", "deliver_hint")
    builder.add_edge("deliver_hint", END)

    # rozwiązane zadanie
    builder.add_conditional_edges("summarize", route_result, {"error": "deliver_error", "ok": "deliver_summary"})
    builder.add_edge("deliver_summary", END)
    builder.add_edge("deliver_error", END)

    return builder.compile(checkpointer=checkpointer)
