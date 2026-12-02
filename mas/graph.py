"""Graf LangGraph odwzorowujący diagram choreografii (raport B, rozdział 3.4)."""

import sqlite3

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from mas.agents import interface, session_coordinator, tutor, verifier
from mas.messages import ACLMessage, Performative, Protocol
from mas.state import AttemptStatus, GraphState, SessionHistory

# Własne typy, które checkpointer może odtworzyć z bazy.
_CHECKPOINT_TYPES = (ACLMessage, Performative, Protocol, AttemptStatus, SessionHistory)


def create_checkpointer(path: str) -> SqliteSaver:
    connection = sqlite3.connect(path, check_same_thread=False)
    serde = JsonPlusSerializer(
        allowed_msgpack_modules=[(t.__module__, t.__name__) for t in _CHECKPOINT_TYPES]
    )
    return SqliteSaver(connection, serde=serde)


def build_graph(checkpointer: SqliteSaver):
    graph = StateGraph(GraphState)

    graph.add_node("start_session", interface.start_session)
    graph.add_node("handle_attempt", interface.handle_attempt)
    graph.add_node("analyze_attempt", session_coordinator.analyze_attempt)
    graph.add_node("request_clarification", session_coordinator.request_clarification)
    graph.add_node("write_hint", session_coordinator.write_hint)
    graph.add_node("verify_hint", verifier.verify_hint)
    graph.add_node("forward_hint", tutor.forward_hint)
    graph.add_node("deliver_hint", session_coordinator.deliver_hint)
    graph.add_node("prepare_summary", session_coordinator.prepare_summary)
    graph.add_node("deliver_summary", session_coordinator.deliver_summary)
    graph.add_node("report_error", tutor.report_error)
    graph.add_node("deliver_error", session_coordinator.deliver_error)

    graph.add_edge(START, "start_session")
    graph.add_edge("start_session", "handle_attempt")
    graph.add_edge("handle_attempt", "analyze_attempt")

    # Bramka: Wynik diagnozy?
    graph.add_conditional_edges(
        "analyze_attempt",
        session_coordinator.route_diagnosis,
        {
            "próba niejasna": "request_clarification",
            "rozwiązane zadanie": "prepare_summary",
            "brak materiałów / błąd": "report_error",
            "wymagana wskazówka": "write_hint",
        },
    )
    graph.add_edge("request_clarification", "analyze_attempt")  # doprecyzowano

    graph.add_edge("write_hint", "verify_hint")
    # Bramka: Zatwierdzono?
    graph.add_conditional_edges(
        "verify_hint",
        verifier.route_verification,
        {
            "zatwierdzono": "forward_hint",
            "niezatwierdzono": "write_hint",
            "limit odrzuceń": "report_error",
        },
    )
    graph.add_edge("forward_hint", "deliver_hint")
    graph.add_edge("deliver_hint", "handle_attempt")  # kolejna próba / następna wskazówka

    graph.add_edge("prepare_summary", "deliver_summary")
    graph.add_edge("deliver_summary", END)  # zadanie rozwiązane
    graph.add_edge("report_error", "deliver_error")
    graph.add_edge("deliver_error", END)  # brak dalszej pomocy

    return graph.compile(checkpointer=checkpointer)
