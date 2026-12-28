"""Testy jednostkowe i integracyjne dla DiagnosisAgent (WF-2, WF-3, WF-4, WF-9, WF-10)."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from chromadb.api.models.Collection import Collection
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from src.agents.coordinator import route_diagnosis
from src.agents.diagnosis import _DiagnosisLLMOutput, _SubgoalEvaluation, clarify_node, diagnosis_node
from src.knowledge_base.curator import get_chroma_collection
from src.schemas.fipa_acl import ACLMessage, AgentName, Performative
from src.schemas.outputs import DiagnosisResult
from src.schemas.state import GraphState

TASK_Z1_TEXT = (
    "Z1. Dla następującej tabeli zysków przy decyzji w warunkach niepewności "
    "wybierz najlepszą opcję A1, A2, A3, A4 zgodnie z kryterium minimalizacji "
    "maksymalnego żalu: Scenariusze 1..5, A1: -100, 160, 40, 200, 0; "
    "A2: 60, 80, 140, 40, 100; A3: 20, 60, -60, 20, 80; A4: -20, -100, -140, -40, 400."
)

SECRET_SOLUTION_MARKER = "TAJNY_WZORZEC_WF4_MINIMAX_REGRET_A2_160"
APPROVED_REF_Z1 = (
    f"{SECRET_SOLUTION_MARKER}: Maksima kolumn wynoszą (60, 160, 140, 200, 400). "
    "Maksymalne żale dla opcji: A1=400, A2=160, A3=320, A4=300. "
    "Optymalna decyzja to A2 z wartością minimalnego maksymalnego żalu 160."
)


def _complete_eval(subgoal: str = "Wykonaj pełne obliczenia i wskaż wynik") -> _SubgoalEvaluation:
    return _SubgoalEvaluation(
        subgoal=subgoal,
        valid_method=True,
        complete_work=True,
        has_placeholder_or_gap=False,
        has_final_answer=True,
    )


class _FakeStructuredRunnable:
    """Atrapa obiektu zwracanego przez `llm.with_structured_output(_DiagnosisLLMOutput)`."""

    def __init__(
        self,
        responses: list[_DiagnosisLLMOutput] | Callable[[list[BaseMessage]], _DiagnosisLLMOutput],
        recorded_prompts: list[list[BaseMessage]],
    ) -> None:
        self._responses = responses
        self._recorded_prompts = recorded_prompts

    def invoke(self, messages: list[BaseMessage], **_: Any) -> _DiagnosisLLMOutput:
        self._recorded_prompts.append(messages)
        if callable(self._responses):
            return self._responses(messages)
        if not self._responses:
            raise AssertionError("FakeDiagnosisLLM otrzymał więcej wywołań niż przewidziano w teście.")
        return self._responses.pop(0)


class FakeDiagnosisLLM:
    """Deterministyczny mock LLM zapisujący prompty wysyłane przez `diagnosis_node`."""

    def __init__(
        self,
        responses: list[_DiagnosisLLMOutput] | Callable[[list[BaseMessage]], _DiagnosisLLMOutput],
    ) -> None:
        self._responses = responses
        self.recorded_prompts: list[list[BaseMessage]] = []

    def with_structured_output(self, schema: type[Any]) -> _FakeStructuredRunnable:
        assert schema is _DiagnosisLLMOutput
        return _FakeStructuredRunnable(self._responses, self.recorded_prompts)

    @property
    def last_human_prompt(self) -> str:
        assert self.recorded_prompts, "LLM nie został jeszcze wywołany."
        return str(self.recorded_prompts[-1][-1].content)


@pytest.fixture()
def populated_kb(tmp_path: Path) -> Collection:
    """Izolowana kolekcja ChromaDB z zadaniem, wzorcem (approved i pending) oraz wykładem."""
    collection = get_chroma_collection(
        chroma_dir=tmp_path / "chroma_diag_test",
        collection_name="diagnosis_unit_tests",
    )
    collection.upsert(
        ids=[
            "task:wdwr_zad.pdf:p1:s0:c0",
            "reference_solution:wdwr_rozw.pdf:p1:s0:c0",
            "reference_solution:wdwr_pending.pdf:p1:s0:c0",
            "material:wdwr02sli.pdf:p14:s0:c0",
        ],
        documents=[
            TASK_Z1_TEXT,
            APPROVED_REF_Z1,
            "NIEZATWIERDZONY_WZORZEC_PENDING_NIE_POBIERAC",
            "Kryterium Savage'a (minimalizacji maksymalnego żalu): dla każdego stanu natury "
            "wyznaczamy najlepszy wynik w kolumnie, a następnie obliczamy żal jako różnicę "
            "między wynikiem najlepszym w kolumnie a wynikiem danej decyzji.",
        ],
        metadatas=[
            {
                "source_file": "wdwr_zad.pdf",
                "slide_or_page": "str. 1",
                "doc_type": "task",
                "status": "approved",
                "task_id": "wdwr_zad:Z1",
            },
            {
                "source_file": "wdwr_rozw.pdf",
                "slide_or_page": "str. 1",
                "doc_type": "reference_solution",
                "status": "approved",
                "task_id": "wdwr_zad:Z1",
            },
            {
                "source_file": "wdwr_pending.pdf",
                "slide_or_page": "str. 1",
                "doc_type": "reference_solution",
                "status": "pending",
                "task_id": "wdwr_zad:Z99",
            },
            {
                "source_file": "wdwr02sli.pdf",
                "slide_or_page": "str. 14",
                "doc_type": "material",
                "status": "approved",
            },
        ],
    )
    return collection


def _build_diagnosis_graph():
    """Buduje minimalny graf LangGraph z osobnym `clarify_node` do testowania `interrupt()` (WF-3)."""
    builder = StateGraph(GraphState)
    builder.add_node("diagnosis", diagnosis_node)
    builder.add_node("clarify", clarify_node)
    builder.add_edge(START, "diagnosis")
    builder.add_conditional_edges(
        "diagnosis",
        route_diagnosis,
        {"error": END, "clarify": "clarify", "solved": END, "hint": END},
    )
    builder.add_edge("clarify", "diagnosis")
    return builder.compile(checkpointer=MemorySaver())


# ---------------------------------------------------------------------------
# WF-2: Dopasowanie zadania ('same', 'variant', 'none') oraz status próby
# ---------------------------------------------------------------------------


def test_wf2_diagnosis_same_task_new_issue_and_acl_log(populated_kb: Collection) -> None:
    """WF-2: Identyczne zadanie z banku ('same') + pierwszy błąd ('new_issue') + pełny log FIPA ACL."""
    fake_llm = FakeDiagnosisLLM(
        [
            _DiagnosisLLMOutput(
                task_match="same",
                matched_task_id="wdwr_zad:Z1",
                subgoals=["Obliczenie macierzy żalu", "Wybór opcji"],
                evaluations=[
                    _SubgoalEvaluation(
                        subgoal="Obliczenie macierzy żalu",
                        valid_method=False,
                        complete_work=True,
                        has_placeholder_or_gap=False,
                        has_final_answer=False,
                    ),
                    _SubgoalEvaluation(
                        subgoal="Wybór opcji",
                        valid_method=False,
                        complete_work=False,
                        has_placeholder_or_gap=False,
                        has_final_answer=False,
                    ),
                ],
                attempt_status="new_issue",
                error_location="Krok 1: wyznaczenie macierzy żalu dla kolumny 1",
                error_description="Obliczyłeś żal względem minimum w kolumnie zamiast względem maksymalnej wypłaty w danym scenariuszu.",
                needs_clarification=False,
            )
        ]
    )

    state: GraphState = {
        "session_id": "sess-wf2-same",
        "task": TASK_Z1_TEXT,
        "attempt": "W kolumnie 1 minimum to -100, więc żal dla A1 wynosi 0, a dla A2 wynosi 160.",
    }
    out = diagnosis_node(
        state,
        config={"configurable": {"llm": fake_llm, "collection": populated_kb}},
    )

    diag: DiagnosisResult = out["diagnosis"]
    assert out["attempt_status"] == "new_issue"
    assert diag.task_match == "same"
    assert diag.matched_task_id == "wdwr_zad:Z1"
    assert diag.error_location is not None and "Krok 1" in diag.error_location
    assert not diag.needs_clarification

    # Weryfikacja komunikacji FIPA ACL w stanie
    acl_log: list[ACLMessage] = out["acl_log"]
    assert len(acl_log) == 4
    assert [m.performative for m in acl_log] == [
        Performative.REQUEST,
        Performative.QUERY_REF,
        Performative.INFORM,
        Performative.INFORM,
    ]
    assert acl_log[0].sender == AgentName.COORDINATOR
    assert acl_log[0].receiver == AgentName.DIAGNOSIS
    assert acl_log[2].sender == AgentName.KNOWLEDGE_BASE
    assert acl_log[2].content["has_reference_solution"] is True  # type: ignore[index]
    assert acl_log[3].sender == AgentName.DIAGNOSIS
    assert acl_log[3].receiver == AgentName.COORDINATOR


def test_wf2_diagnosis_variant_task_and_solved(populated_kb: Collection) -> None:
    """WF-2: Wariant zadania z banku ('variant') i kompletne poprawne rozwiązanie ('solved')."""
    fake_llm = FakeDiagnosisLLM(
        [
            _DiagnosisLLMOutput(
                task_match="variant",
                matched_task_id="wdwr_zad:Z1",
                subgoals=["Wyznaczenie maksimów kolumn i wektora żali", "Wybór optymalnej opcji"],
                evaluations=[
                    _complete_eval("Wyznaczenie maksimów kolumn i wektora żali"),
                    _complete_eval("Wybór optymalnej opcji"),
                ],
                attempt_status="solved",
                error_location=None,
                error_description=None,
                needs_clarification=False,
            )
        ]
    )

    variant_task = (
        "Dla tabeli zysków przy decyzji w warunkach niepewności wybierz najlepszą opcję "
        "A1, A2, A3, A4 zgodnie z kryterium minimalizacji maksymalnego żalu: "
        "Scenariusze 1..5, A1: -50, 180, 40, 210, 0; A2: 70, 90, 150, 50, 110; "
        "A3: 20, 60, -60, 20, 80; A4: -20, -100, -140, -40, 420. "
        "Dodatkowo podaj wektor maksymalnych żali dla każdej opcji."
    )
    state: GraphState = {
        "session_id": "sess-wf2-variant",
        "task": variant_task,
        "attempt": "Maksima kolumn: (70, 180, 150, 210, 420). Wektor maks. żali: (420, 310, 340, 280). Wybieram A4.",
    }
    out = diagnosis_node(
        state,
        config={"configurable": {"llm": fake_llm, "collection": populated_kb}},
    )

    diag: DiagnosisResult = out["diagnosis"]
    assert out["attempt_status"] == "solved"
    assert diag.task_match == "variant"
    assert diag.matched_task_id == "wdwr_zad:Z1"
    assert diag.error_location is None
    assert diag.error_description is None


def test_wf2_diagnosis_unknown_task_forces_none_and_null_id(populated_kb: Collection) -> None:
    """WF-2: Zadanie spoza banku ('none') wymusza `matched_task_id=None` nawet przy błędnej sugestii LLM."""
    fake_llm = FakeDiagnosisLLM(
        [
            _DiagnosisLLMOutput(
                task_match="same",  # celowo błędna wartość z LLM — węzeł musi ją nadpisać na 'none'
                matched_task_id="wdwr_zad:Z1",
                attempt_status="new_issue",
                error_location="Ograniczenie zasobów",
                error_description="Brak warunku nieujemności zmiennych decyzyjnych.",
                needs_clarification=False,
            )
        ]
    )

    state: GraphState = {
        "session_id": "sess-wf2-none",
        "task": "Rozwiąż metodą simpleks zadanie maksymalizacji 3x1 + 5x2 przy ograniczeniu x1 + 2x2 <= 10.",
        "attempt": "Przyjmuję x1 = 10, x2 = 0 i otrzymuję wartość funkcji celu 30.",
    }
    out = diagnosis_node(
        state,
        config={"configurable": {"llm": fake_llm, "collection": populated_kb}},
    )

    diag: DiagnosisResult = out["diagnosis"]
    assert diag.task_match == "none"
    assert diag.matched_task_id is None
    assert out["has_reference"] is False
    assert "brak kandydata w banku zadań" in fake_llm.last_human_prompt


def test_wf2_diagnosis_detects_same_issue_from_previous_state(populated_kb: Collection) -> None:
    """WF-2: Wykrycie powtórzenia tego samego błędu ('same_issue') na podstawie poprzedniej diagnozy."""
    previous_diag = DiagnosisResult(
        task_match="same",
        matched_task_id="wdwr_zad:Z1",
        attempt_status="new_issue",
        error_location="Krok 2: wybór opcji z wektora maksymalnych żali",
        error_description="Wybrałeś maksimum zamiast minimum z maksymalnych żali.",
    )
    fake_llm = FakeDiagnosisLLM(
        [
            _DiagnosisLLMOutput(
                task_match="same",
                matched_task_id="wdwr_zad:Z1",
                attempt_status="same_issue",
                error_location="Krok 2: wybór opcji z wektora maksymalnych żali",
                error_description="Nadal wybierasz największy maksymalny żal (A1) zamiast najmniejszego.",
                needs_clarification=False,
            )
        ]
    )

    state: GraphState = {
        "session_id": "sess-wf2-same-issue",
        "task": TASK_Z1_TEXT,
        "attempt": "Policzylem dobrze maksima żalu: A1=400, A2=160, A3=320, A4=300, więc biorę A1 bo 400 jest największe.",
        "diagnosis": previous_diag,
    }
    out = diagnosis_node(
        state,
        config={"configurable": {"llm": fake_llm, "collection": populated_kb}},
    )

    assert out["attempt_status"] == "same_issue"
    assert out["diagnosis"].attempt_status == "same_issue"
    assert "Krok 2: wybór opcji z wektora maksymalnych żali" in fake_llm.last_human_prompt


# ---------------------------------------------------------------------------
# WF-3: Wstrzymanie grafu przez osobny `clarify_node` i brak replayu LLM
# ---------------------------------------------------------------------------


def test_wf3_quick_clarity_interrupt_and_resume_in_langgraph(populated_kb: Collection) -> None:
    """WF-3: Próba 'nie wiem' zatrzymuje graf w `clarify_node` bez wywołania LLM, a `resume` wznawia diagnozę."""
    fake_llm = FakeDiagnosisLLM(
        [
            _DiagnosisLLMOutput(
                task_match="same",
                matched_task_id="wdwr_zad:Z1",
                attempt_status="new_issue",
                error_location="Krok 1: obliczenie żalu dla A4 w kolumnie 1",
                error_description="Sprawdź różnicę między najlepszym wynikiem w pierwszej kolumnie a wypłatą dla A4.",
                needs_clarification=False,
            )
        ]
    )

    graph = _build_diagnosis_graph()
    run_config = {
        "configurable": {
            "thread_id": "thread-wf3-quick",
            "llm": fake_llm,
            "collection": populated_kb,
        }
    }

    # 1. Pierwsze wywołanie zatrzymuje się na heurystyce WF-3 (bez wywoływania LLM)
    paused_state = graph.invoke(
        {
            "session_id": "sess-wf3-quick",
            "task": TASK_Z1_TEXT,
            "attempt": "nie wiem",
        },
        config=run_config,
    )
    assert "__interrupt__" in paused_state
    interrupt_payload = paused_state["__interrupt__"][0].value
    assert interrupt_payload["workflow"] == "WF-3"
    assert interrupt_payload["agent"] == AgentName.DIAGNOSIS.value
    assert len(fake_llm.recorded_prompts) == 0

    # 2. Wznowienie grafu w `clarify_node` i ponowne wejście do `diagnosis_node`
    resumed_state = graph.invoke(
        Command(resume="Zacząłem od maksimów kolumn i dla A4 w kolumnie 1 wyszło mi 40."),
        config=run_config,
    )
    assert "__interrupt__" not in resumed_state
    assert resumed_state["attempt_status"] == "new_issue"
    assert "Doprecyzowanie studenta:" in resumed_state["attempt"]
    assert resumed_state["clarification"].startswith("Zacząłem od maksimów")
    assert len(fake_llm.recorded_prompts) == 1

    actions = [m.content.get("action") for m in resumed_state["acl_log"]]
    assert "request_clarification" in actions
    assert "provide_clarification" in actions
    assert any(m.sender == AgentName.STUDENT and m.performative == Performative.INFORM for m in resumed_state["acl_log"])


def test_wf3_llm_triggered_clarification_interrupt_without_llm_replay(populated_kb: Collection) -> None:
    """WF-3: Niejasny zapis pauzuje się w `clarify_node`, a `Command(resume=...)` nie powtarza pierwszego wywołania LLM."""
    unclear_response = _DiagnosisLLMOutput(
        task_match="same",
        matched_task_id="wdwr_zad:Z1",
        attempt_status="unclear",
        needs_clarification=True,
        clarification_question="Doprecyzuj proszę, według jakiego założenia lub kroku wybrałeś opcję A2?",
    )
    solved_response = _DiagnosisLLMOutput(
        task_match="same",
        matched_task_id="wdwr_zad:Z1",
        subgoals=["Wyznaczenie wektora żali i wybór opcji"],
        evaluations=[_complete_eval("Wyznaczenie wektora żali i wybór opcji")],
        attempt_status="solved",
        needs_clarification=False,
    )
    # Dokładnie 2 wywołania LLM: 1. przed pauzą, 2. po wznowieniu z doprecyzowaniem (brak replayu)
    fake_llm = FakeDiagnosisLLM([unclear_response, solved_response])

    graph = _build_diagnosis_graph()
    run_config = {
        "configurable": {
            "thread_id": "thread-wf3-llm",
            "llm": fake_llm,
            "collection": populated_kb,
        }
    }

    paused_state = graph.invoke(
        {
            "session_id": "sess-wf3-llm",
            "task": TASK_Z1_TEXT,
            "attempt": "Wyszło mi A2 po policzeniu tabeli.",
        },
        config=run_config,
    )
    assert "__interrupt__" in paused_state
    assert "założenia lub kroku" in paused_state["__interrupt__"][0].value["question"]
    assert len(fake_llm.recorded_prompts) == 1

    resumed_state = graph.invoke(
        Command(resume="Liczyłem kryterium minimalizacji maksymalnego żalu: wektor (400, 160, 320, 300), minimum 160 dla A2."),
        config=run_config,
    )
    assert "__interrupt__" not in resumed_state
    assert resumed_state["attempt_status"] == "solved"
    assert len(fake_llm.recorded_prompts) == 2
    assert "Doprecyzowanie studenta:" in fake_llm.last_human_prompt
    assert "nie żądaj kolejnego" in fake_llm.last_human_prompt

    actions = [m.content.get("action") for m in resumed_state["acl_log"]]
    assert "clarification_needed" in actions
    assert "request_clarification" in actions
    assert "provide_clarification" in actions


def test_wf1_recognized_text_is_not_treated_as_student_attempt(populated_kb: Collection) -> None:
    """WF-1/WF-3: Brak próby studenta z wypełnionym `recognized_text` wyzwala doprecyzowanie bez LLM."""
    fake_llm = FakeDiagnosisLLM([])
    out = diagnosis_node(
        {
            "session_id": "sess-wf1-ocr-only",
            "task": TASK_Z1_TEXT,
            "recognized_text": TASK_Z1_TEXT,
            "attempt": "",
        },
        config={"configurable": {"llm": fake_llm, "collection": populated_kb}},
    )

    assert out["attempt_status"] == "unclear"
    assert out["diagnosis"].needs_clarification is True
    assert len(fake_llm.recorded_prompts) == 0


# ---------------------------------------------------------------------------
# WF-9: Deterministyczna blokada fałszywego `solved`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("attempt_text", "evaluations"),
    [
        (
            "Tabela żalu: [wpisz wartości z klucza]. Wybieram A2.",
            [_complete_eval("Wyznaczenie tabeli żalu"), _complete_eval("Wybór opcji")],
        ),
        (
            "Wybieram A2.",
            [
                _SubgoalEvaluation(
                    subgoal="Wyznaczenie tabeli żalu",
                    valid_method=True,
                    complete_work=False,
                    has_placeholder_or_gap=True,
                    has_final_answer=False,
                ),
                _complete_eval("Wybór opcji"),
            ],
        ),
        ("Wybieram A2.", []),
    ],
)
def test_wf9_incomplete_or_placeholder_attempt_cannot_be_solved(
    populated_kb: Collection,
    attempt_text: str,
    evaluations: list[_SubgoalEvaluation],
) -> None:
    """WF-9: Próba z lukami/placeholderami nie może dostać statusu `solved` nawet przy takiej sugestii LLM."""
    fake_llm = FakeDiagnosisLLM(
        [
            _DiagnosisLLMOutput(
                task_match="same",
                matched_task_id="wdwr_zad:Z1",
                subgoals=["Wyznaczenie tabeli żalu", "Wybór opcji"],
                evaluations=evaluations,
                attempt_status="solved",
                needs_clarification=False,
            )
        ]
    )

    out = diagnosis_node(
        {
            "session_id": "sess-wf9-incomplete",
            "task": TASK_Z1_TEXT,
            "attempt": attempt_text,
        },
        config={"configurable": {"llm": fake_llm, "collection": populated_kb}},
    )

    assert out["attempt_status"] == "new_issue"
    assert out["diagnosis"].error_description


# ---------------------------------------------------------------------------
# WF-4: Ochrona wzorca rozwiązania oraz izolacja `course_id`
# ---------------------------------------------------------------------------


def test_wf4_reference_solution_consumed_internally_without_leaking(populated_kb: Collection) -> None:
    """WF-4: Diagnosta otrzymuje zatwierdzony wzorzec w prompcie, ale nie ujawnia go w wyniku ani ACL."""
    fake_llm = FakeDiagnosisLLM(
        [
            _DiagnosisLLMOutput(
                task_match="same",
                matched_task_id="wdwr_zad:Z1",
                attempt_status="new_issue",
                error_location="Krok 1: wyznaczenie maksimów w kolumnach",
                error_description="Sprawdź ponownie najwyższą wartość w drugiej oraz piątej kolumnie tabeli wypłat.",
                needs_clarification=False,
            )
        ]
    )

    state: GraphState = {
        "session_id": "sess-wf4-isolation",
        "task": TASK_Z1_TEXT,
        "attempt": "Przyjąłem maksima kolumn jako (60, 80, 140, 200, 100) i dalej liczyłem żal.",
    }
    out = diagnosis_node(
        state,
        config={"configurable": {"llm": fake_llm, "collection": populated_kb}},
    )

    assert SECRET_SOLUTION_MARKER in fake_llm.last_human_prompt
    assert APPROVED_REF_Z1 in fake_llm.last_human_prompt
    assert out["has_reference"] is True

    serialized_output = str(out["diagnosis"].model_dump()) + str(out["acl_log"])
    assert SECRET_SOLUTION_MARKER not in serialized_output
    assert "Optymalna decyzja to A2" not in serialized_output


def test_wf4_redacts_leaked_reference_numbers_and_vectors(populated_kb: Collection) -> None:
    """WF-4: Liczby i ciągi liczb ze wzorca (nawet zgadnięte przez studenta) są redagowane w diagnozie."""
    fake_llm = FakeDiagnosisLLM(
        [
            _DiagnosisLLMOutput(
                task_match="same",
                matched_task_id="wdwr_zad:Z1",
                attempt_status="new_issue",
                error_location="Krok 1",
                error_description="Wektor maksimów to (60, 160, 140, 200, 400), a maksymalny żal A4 wynosi 300.",
                needs_clarification=False,
            )
        ]
    )

    out = diagnosis_node(
        {
            "session_id": "sess-wf4-redact",
            "task": TASK_Z1_TEXT,
            "attempt": "Zgaduję, że maksymalny żal A4 to 300.",
        },
        config={"configurable": {"llm": fake_llm, "collection": populated_kb}},
    )

    desc = out["diagnosis"].error_description or ""
    assert "[ukryte wartości z klucza]" in desc
    assert "300" not in desc
    assert "140, 200" not in desc
    assert out["acl_log"][-1].content["leaked_numbers_redacted"] >= 5  # type: ignore[index]


def test_wf4_ignores_unapproved_pending_reference_solution(populated_kb: Collection) -> None:
    """WF-4 + kurator: Wzorce ze statusem 'pending' nie są pobierane nawet dla znanego task_id."""
    populated_kb.upsert(
        ids=["task:wdwr_pending.pdf:p1:s0:c0"],
        documents=["Z99. Zadanie testowe z niezatwierdzonym rozwiązaniem w bazie."],
        metadatas=[
            {
                "source_file": "wdwr_pending.pdf",
                "slide_or_page": "str. 1",
                "doc_type": "task",
                "status": "approved",
                "task_id": "wdwr_zad:Z99",
            }
        ],
    )

    fake_llm = FakeDiagnosisLLM(
        [
            _DiagnosisLLMOutput(
                task_match="same",
                matched_task_id="wdwr_zad:Z99",
                attempt_status="new_issue",
                error_location="Krok 1",
                error_description="Błąd w pierwszym kroku obliczeń.",
                needs_clarification=False,
            )
        ]
    )

    out = diagnosis_node(
        {
            "session_id": "sess-wf4-pending",
            "task": "Z99. Zadanie testowe z niezatwierdzonym rozwiązaniem w bazie.",
            "attempt": "Moja próba rozwiązania zadania Z99 krok po kroku.",
        },
        config={"configurable": {"llm": fake_llm, "collection": populated_kb}},
    )

    assert "NIEZATWIERDZONY_WZORZEC_PENDING" not in fake_llm.last_human_prompt
    kb_inform = [m for m in out["acl_log"] if m.sender == AgentName.KNOWLEDGE_BASE and m.performative == Performative.INFORM][0]
    assert kb_inform.content["has_reference_solution"] is False  # type: ignore[index]
    assert out["has_reference"] is False


def test_wf2_course_id_isolates_materials(tmp_path: Path) -> None:
    """Izolacja RAG: `course_id` wyklucza materiały z innych przedmiotów mimo podobnej treści."""
    collection = get_chroma_collection(
        chroma_dir=tmp_path / "chroma_course_isolation",
        collection_name="diagnosis_course_tests",
    )
    collection.upsert(
        ids=["task:wdwr:z1", "material:wdwr:s14", "material:mom:s55"],
        documents=[
            TASK_Z1_TEXT,
            "WDWR_MATERIAL_MARKER: Kryterium minimalizacji maksymalnego żalu dla tabeli zysków.",
            "MOM_OBCY_MARKER: Tabela zysków, wybierz najlepszą opcję A1, A2, A3, A4 — dylemat więźnia.",
        ],
        metadatas=[
            {
                "source_file": "wdwr_zad.pdf",
                "slide_or_page": "str. 1",
                "doc_type": "task",
                "status": "approved",
                "task_id": "wdwr_zad:Z1",
                "course_id": "wdwr",
            },
            {
                "source_file": "wdwr02sli.pdf",
                "slide_or_page": "str. 14",
                "doc_type": "material",
                "status": "approved",
                "course_id": "wdwr",
            },
            {
                "source_file": "mom_w14.pdf",
                "slide_or_page": "str. 55",
                "doc_type": "material",
                "status": "approved",
                "course_id": "mom",
            },
        ],
    )

    fake_llm = FakeDiagnosisLLM(
        [
            _DiagnosisLLMOutput(
                task_match="same",
                matched_task_id="wdwr_zad:Z1",
                attempt_status="new_issue",
                error_location="Krok 1",
                error_description="Błąd w definicji miary żalu.",
                needs_clarification=False,
            )
        ]
    )

    diagnosis_node(
        {
            "session_id": "sess-course-wdwr",
            "course_id": "wdwr",
            "task": TASK_Z1_TEXT,
            "attempt": "Liczyłem żal względem minimum w wierszu.",
        },
        config={"configurable": {"llm": fake_llm, "collection": collection, "min_material_similarity": 0.0}},
    )

    assert "WDWR_MATERIAL_MARKER" in fake_llm.last_human_prompt
    assert "MOM_OBCY_MARKER" not in fake_llm.last_human_prompt


# ---------------------------------------------------------------------------
# WF-10: Bezpieczna obsługa błędów API (czytelny komunikat dla studenta)
# ---------------------------------------------------------------------------


def test_wf10_api_failure_records_friendly_error_and_technical_acl(populated_kb: Collection) -> None:
    """WF-10: Błąd LLM zapisuje czytelny komunikat w `error`, a surowy wyjątek tylko w `technical_reason`."""

    def _raise_rate_limit(_: Any) -> _DiagnosisLLMOutput:
        raise RuntimeError("429 Too Many Requests: Groq rate limit exceeded")

    failing_llm = FakeDiagnosisLLM(_raise_rate_limit)
    out = diagnosis_node(
        {
            "session_id": "sess-wf10-fail",
            "task": TASK_Z1_TEXT,
            "attempt": "Moja próba obliczenia żalu w tabeli wypłat dla opcji A1..A4.",
        },
        config={"configurable": {"llm": failing_llm, "collection": populated_kb}},
    )

    assert "error" in out and out["error"]
    assert "429" not in out["error"]
    assert "limit" in out["error"].lower()
    failure_msg = out["acl_log"][-1]
    assert failure_msg.performative == Performative.FAILURE
    assert failure_msg.sender == AgentName.DIAGNOSIS
    assert failure_msg.receiver == AgentName.COORDINATOR
    assert "429" in str(failure_msg.content["technical_reason"])


def test_wf3_llm_output_accepts_null_subgoals_and_evaluations() -> None:
    schema = _DiagnosisLLMOutput.model_json_schema()
    assert any(opt.get("type") == "null" for opt in schema["properties"]["evaluations"]["anyOf"])
    assert any(opt.get("type") == "null" for opt in schema["properties"]["subgoals"]["anyOf"])
    parsed = _DiagnosisLLMOutput.model_validate(
        {
            "task_match": "same",
            "matched_task_id": "wdwr_zad:Z1",
            "needs_clarification": True,
            "clarification_question": "Opisz swoje kroki.",
            "subgoals": None,
            "evaluations": None,
            "attempt_status": "unclear",
            "error_location": None,
            "error_description": None,
        }
    )
    assert parsed.subgoals is None and parsed.evaluations is None
