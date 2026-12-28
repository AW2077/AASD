import inspect
import json
import re
import sqlite3
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

import streamlit as st
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from src.agents.interface import interface_node
from src.config import CHECKPOINT_DB
from src.knowledge_base.curator import (
    add_material,
    approve_material,
    index_all_materials,
    list_materials,
    update_material,
    withdraw_material,
)
from src.schemas import CHECKPOINT_TYPES, GraphState
from src.schemas.outputs import DocType

st.set_page_config(
    page_title="QuadAgents",
    layout="wide",
    initial_sidebar_state="expanded",
)

DOC_TYPE_LABELS: dict[DocType, str] = {
    "material": "Notatki / slajdy",
    "task": "Arkusz z zadaniami",
    "reference_solution": "Wzorzec rozwiązania",
}

_ORDERED_LIST_ESCAPE_RE = re.compile(r"^(\s*\d+)\)\s+", re.MULTILINE)


def _escape_md_paren_lists(text: str) -> str:
    return _ORDERED_LIST_ESCAPE_RE.sub(r"\1\\. ", text)


def _set_flash(kind: str, message: str) -> None:
    st.session_state["curator_flash"] = {"kind": kind, "message": message}


def _render_flash() -> None:
    flash = st.session_state.pop("curator_flash", None)
    if not flash:
        return
    kind = flash.get("kind")
    msg = str(flash.get("message", ""))
    if kind == "success":
        st.success(msg)
    elif kind == "warning":
        st.warning(msg)
    elif kind == "error":
        st.error(msg)
    else:
        st.info(msg)


def _call_curator_with_ocr(fn: Any, use_ocr: bool, *args: Any, **kwargs: Any) -> Any:
    sig = inspect.signature(fn)
    if "use_gemini_ocr" in sig.parameters:
        kwargs["use_gemini_ocr"] = use_ocr
    return fn(*args, **kwargs)


@st.cache_resource
def load_graph() -> tuple[Any, str | None]:
    CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
    serde = JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES)
    checkpointer = SqliteSaver(conn, serde=serde)

    warning_msg: str | None = None
    try:
        from src.graph import workflow as wf_module
    except ModuleNotFoundError as exc:
        if exc.name in {"src.graph", "src.graph.workflow"}:
            warning_msg = (
                "Brak modułu `src.graph.workflow` — uruchomiono tryb podglądu "
                "samego `interface_node`."
            )
        else:
            warning_msg = f"Błąd zależności przy imporcie `src.graph.workflow`: {exc}"
    except Exception as exc:
        warning_msg = f"Nie udało się załadować `src.graph.workflow`: {exc}"
    else:
        if hasattr(wf_module, "build_graph"):
            return wf_module.build_graph(checkpointer=checkpointer), None
        if hasattr(wf_module, "compile_graph"):
            return wf_module.compile_graph(checkpointer=checkpointer), None
        warning_msg = (
            "Moduł `src.graph.workflow` nie udostępnia `build_graph` ani `compile_graph`."
        )

    builder = StateGraph(GraphState)
    builder.add_node("interface", interface_node)
    builder.add_edge(START, "interface")
    builder.add_edge("interface", END)
    return builder.compile(checkpointer=checkpointer), warning_msg


def list_saved_sessions(db_path: Path = CHECKPOINT_DB) -> list[str]:
    if not db_path.exists():
        return []
    try:
        with sqlite3.connect(str(db_path)) as conn:
            rows = conn.execute(
                "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY MAX(rowid) DESC"
            ).fetchall()
            return [str(row[0]) for row in rows]
    except sqlite3.Error:
        return []


def get_config(session_id: str, course_id: str | None = None) -> dict[str, Any]:
    configurable: dict[str, Any] = {"thread_id": session_id}
    if course_id:
        configurable["course_id"] = course_id
    return {"configurable": configurable}


def get_interrupt_payload(snapshot: Any) -> dict[str, Any] | None:
    interrupts = getattr(snapshot, "interrupts", None)
    if not interrupts:
        return None
    raw = interrupts[0].value
    return raw if isinstance(raw, dict) else {"question": str(raw)}


def get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def format_citations(citations: list[Any]) -> str:
    parts = []
    for citation in citations:
        source = get_field(citation, "source_file", "")
        page = get_field(citation, "slide_or_page", "")
        if source:
            parts.append(f"`{source}` ({page})" if page else f"`{source}`")
    return ", ".join(parts)


def _on_select_saved_session() -> None:
    selected = st.session_state.get("saved_session_select")
    if selected and selected != "(bieżąca)":
        st.session_state.session_id = selected


def render_sidebar(graph: Any) -> tuple[str, str]:
    st.sidebar.title("QuadAgents")
    st.sidebar.caption("Asystent rozwiązywania zadań")

    if "session_id" not in st.session_state:
        st.session_state.session_id = f"session-{uuid4().hex[:8]}"
    if "saved_session_select" not in st.session_state:
        st.session_state.saved_session_select = "(bieżąca)"

    if st.sidebar.button("Nowa sesja", type="primary", use_container_width=True):
        st.session_state.session_id = f"session-{uuid4().hex[:8]}"
        st.session_state.saved_session_select = "(bieżąca)"
        st.session_state.pop("pending_delete_key", None)
        st.rerun()

    course_id = st.sidebar.text_input(
        "Kurs (course_id, opcjonalnie)",
        value=str(st.session_state.get("course_id", "")),
        placeholder="np. aasd-2026",
    ).strip()
    st.session_state["course_id"] = course_id

    st.sidebar.divider()

    saved_sessions = list_saved_sessions()
    if saved_sessions:
        options = ["(bieżąca)"] + saved_sessions
        if st.session_state.saved_session_select not in options:
            st.session_state.saved_session_select = "(bieżąca)"
        st.sidebar.selectbox(
            "Zapisane sesje",
            options=options,
            key="saved_session_select",
            on_change=_on_select_saved_session,
        )

    manual_id = st.sidebar.text_input("ID sesji", value=st.session_state.session_id)
    if manual_id.strip() and manual_id.strip() != st.session_state.session_id:
        st.session_state.session_id = manual_id.strip()
        st.rerun()

    snapshot = graph.get_state(get_config(st.session_state.session_id, course_id or None))
    values = snapshot.values or {}
    if values:
        st.sidebar.divider()
        col1, col2 = st.sidebar.columns(2)
        col1.metric("Poziom", f"{values.get('help_level') or 0}/3")
        col2.metric("Status", str(values.get("attempt_status") or "—"))

    return str(st.session_state.session_id), course_id


def render_onboarding(graph: Any, session_id: str, course_id: str) -> None:
    st.subheader("Nowe zadanie")
    input_mode = st.radio(
        "Źródło treści",
        options=["Tekst", "Zdjęcie (OCR)"],
        horizontal=True,
        label_visibility="collapsed",
    )

    with st.container(border=True):
        with st.form("new_task_form", border=False):
            task_text = ""
            uploaded_image = None

            if input_mode == "Tekst":
                task_text = st.text_area(
                    "Treść zadania",
                    height=130,
                    placeholder="Wpisz lub wklej treść zadania...",
                )
            else:
                uploaded_image = st.file_uploader(
                    "Zdjęcie zadania",
                    type=["png", "jpg", "jpeg"],
                )

            attempt_text = st.text_area(
                "Twoja dotychczasowa próba",
                height=110,
                placeholder="Opisz swoje dotychczasowe obliczenia lub miejsce, w którym utknąłeś...",
            )

            submitted = st.form_submit_button("Rozpocznij sesję", type="primary")

        if submitted:
            payload: dict[str, Any] = {
                "session_id": session_id,
                "attempt": attempt_text.strip(),
                "next_hint_request": False,
            }
            if course_id:
                payload["course_id"] = course_id

            if input_mode == "Zdjęcie (OCR)":
                if uploaded_image is None:
                    st.warning("Załącz plik ze zdjęciem zadania.")
                else:
                    payload["image_bytes"] = uploaded_image.getvalue()
                    payload["image_mime_type"] = uploaded_image.type or "image/png"
                    payload["task"] = ""
                    with st.spinner("Przetwarzanie zgłoszenia..."):
                        graph.invoke(payload, get_config(session_id, course_id or None))
                    st.rerun()
            else:
                if not task_text.strip():
                    st.warning("Wpisz treść zadania.")
                else:
                    payload["task"] = task_text.strip()
                    with st.spinner("Przetwarzanie zgłoszenia..."):
                        graph.invoke(payload, get_config(session_id, course_id or None))
                    st.rerun()


def render_interrupt(
    graph: Any,
    session_id: str,
    course_id: str,
    values: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    config = get_config(session_id, course_id or None)
    question = payload.get("question", "Wymagane potwierdzenie:")
    is_ocr = payload.get("agent") == "InterfaceAgent" or "recognized_text" in payload

    with st.chat_message("assistant"):
        st.markdown(_escape_md_paren_lists(str(question)))

        if is_ocr:
            with st.form("ocr_confirm_form"):
                edited_task = st.text_area(
                    "Odczytana treść zadania",
                    value=str(payload.get("recognized_text", "")),
                    height=160,
                )
                edited_attempt = st.text_area(
                    "Twoja dotychczasowa próba",
                    value=str(values.get("attempt", "")),
                    height=100,
                )
                confirmed = st.form_submit_button("Zatwierdź treść", type="primary")

            if confirmed:
                if not edited_task.strip():
                    st.error("Treść zadania po OCR nie może być pusta.")
                else:
                    with st.spinner("Przetwarzanie..."):
                        graph.invoke(
                            Command(
                                resume={
                                    "task": edited_task.strip(),
                                    "attempt": edited_attempt.strip(),
                                }
                            ),
                            config,
                        )
                    st.rerun()
        else:
            with st.form("clarification_form"):
                reply = st.text_area(
                    "Twoja odpowiedź",
                    height=110,
                    placeholder="Doprecyzuj swój tok rozumowania lub brakujący krok...",
                )
                sent = st.form_submit_button("Wyślij odpowiedź", type="primary")

            if sent:
                if not reply.strip():
                    st.error("Wpisz odpowiedź przed wysłaniem.")
                else:
                    with st.spinner("Analizuję odpowiedź..."):
                        graph.invoke(Command(resume=reply.strip()), config)
                    st.rerun()


def render_chat_history(values: dict[str, Any]) -> None:
    history = values.get("session_history") or []
    last_rendered_hint = None
    history_attempts: list[str] = []

    for entry in history:
        data = entry.model_dump() if hasattr(entry, "model_dump") else dict(entry)
        attempt = data.get("attempt")
        hint = data.get("hint")
        level = data.get("help_level")

        if attempt:
            history_attempts.append(str(attempt))
            with st.chat_message("user"):
                st.markdown(_escape_md_paren_lists(str(attempt)))

        if hint:
            last_rendered_hint = str(hint)
            with st.chat_message("assistant"):
                if level:
                    st.caption(f"Wskazówka • Poziom {level}/3")
                st.markdown(_escape_md_paren_lists(str(hint)))
                sources = format_citations(data.get("citations") or [])
                if sources:
                    st.caption(f"Źródła: {sources}")

    # Pokaż bieżącą próbę, jeśli jeszcze nie trafiła do historii (1. tura lub doprecyzowanie)
    current_attempt = values.get("attempt")
    if current_attempt and (not history_attempts or history_attempts[-1] != str(current_attempt)):
        with st.chat_message("user"):
            st.markdown(_escape_md_paren_lists(str(current_attempt)))

    approved_hint = values.get("approved_hint")
    if approved_hint is not None:
        hint_text = str(get_field(approved_hint, "text", ""))
        hint_level = get_field(approved_hint, "level", values.get("help_level"))
        citations = get_field(approved_hint, "citations", []) or []

        if hint_text and hint_text != last_rendered_hint:
            with st.chat_message("assistant"):
                if hint_level:
                    st.caption(f"Wskazówka • Poziom {hint_level}/3")
                st.markdown(_escape_md_paren_lists(hint_text))
                sources = format_citations(citations)
                if sources:
                    st.caption(f"Źródła: {sources}")

    summary = values.get("summary")
    if summary is not None:
        summary_text = str(get_field(summary, "summary", ""))
        key_concepts = get_field(summary, "key_concepts", []) or []
        with st.chat_message("assistant"):
            st.success("Zadanie rozwiązane")
            if summary_text:
                st.markdown(_escape_md_paren_lists(summary_text))
            if key_concepts:
                st.markdown("**Kluczowe pojęcia:**")
                for concept in key_concepts:
                    st.markdown(f"- {_escape_md_paren_lists(str(concept))}")


def render_student_tab(graph: Any, session_id: str, course_id: str) -> None:
    config = get_config(session_id, course_id or None)
    snapshot = graph.get_state(config)
    values: dict[str, Any] = dict(snapshot.values) if snapshot.values else {}
    interrupt_payload = get_interrupt_payload(snapshot)

    if values.get("error"):
        st.error(str(values["error"]))

    current_task = values.get("task")

    if not current_task and interrupt_payload is None:
        render_onboarding(graph, session_id, course_id)
        return

    if current_task:
        with st.expander("Treść zadania", expanded=True):
            st.markdown(_escape_md_paren_lists(str(current_task)))

    render_chat_history(values)

    if interrupt_payload is not None:
        render_interrupt(graph, session_id, course_id, values, interrupt_payload)
        return

    if values.get("summary") is not None:
        return

    with st.container(border=True):
        with st.form("next_turn_form", clear_on_submit=True, border=False):
            new_attempt = st.text_area(
                "Kolejna próba rozwiązania",
                height=100,
                placeholder="Wpisz poprawione obliczenia lub kolejny krok...",
                label_visibility="collapsed",
            )
            col_send, col_hint = st.columns([2, 1])
            send_attempt = col_send.form_submit_button(
                "Wyślij próbę",
                type="primary",
                use_container_width=True,
            )
            ask_hint = col_hint.form_submit_button(
                "Więcej pomocy",
                use_container_width=True,
            )

        if send_attempt:
            if not new_attempt.strip():
                st.warning("Wpisz treść nowej próby.")
            else:
                with st.spinner("Analizuję próbę..."):
                    payload: dict[str, Any] = {
                        "session_id": session_id,
                        "task": current_task,
                        "attempt": new_attempt.strip(),
                        "next_hint_request": False,
                    }
                    if course_id:
                        payload["course_id"] = course_id
                    graph.invoke(payload, config)
                st.rerun()

        if ask_hint:
            with st.spinner("Przygotowuję kolejną wskazówkę..."):
                payload = {
                    "session_id": session_id,
                    "task": current_task,
                    "attempt": new_attempt.strip() or values.get("attempt", ""),
                    "next_hint_request": True,
                }
                if course_id:
                    payload["course_id"] = course_id
                graph.invoke(payload, config)
            st.rerun()


def render_curator_tab(course_id: str) -> None:
    _render_flash()

    head_left, head_ocr, head_right = st.columns([3.2, 1.3, 1.3])
    head_left.subheader("Baza materiałów")
    sync_ocr = head_ocr.checkbox("OCR przy sync", value=False, key="sync_ocr_checkbox")
    if head_right.button("Synchronizuj bazę", use_container_width=True):
        st.session_state.pop("curator_warnings", None)
        with st.spinner("Indeksowanie materiałów..."):
            stats = _call_curator_with_ocr(index_all_materials, sync_ocr)
        _set_flash(
            "success",
            f"Zaindeksowano: approved={stats['approved']}, pending={stats['pending']}",
        )
        st.rerun()

    with st.expander("Dodaj lub zaktualizuj plik PDF", expanded=False):
        mode = st.radio(
            "Tryb",
            options=["Dodaj nowy", "Zaktualizuj istniejący"],
            horizontal=True,
            label_visibility="collapsed",
        )
        doc_type: DocType = st.selectbox(
            "Kategoria",
            options=list(DOC_TYPE_LABELS.keys()),
            format_func=lambda key: DOC_TYPE_LABELS[key],
        )
        material_course = st.text_input(
            "Kurs materiału (opcjonalnie)",
            value=course_id,
            key="curator_course_id",
        ).strip()

        if doc_type == "reference_solution":
            st.caption(
                "Plik wzorca musi mieć taką samą nazwę jak arkusz zadań (np. `wdwr_zad.pdf`) "
                "oraz nagłówki zadań w formacie `Z1.`, `Z2.` lub `Zadanie 1.`."
            )

        with st.form("curator_upload_form", border=False):
            pdf_file = st.file_uploader("Plik PDF", type=["pdf"])
            use_ocr = st.checkbox("Użyj OCR (dla skanów PDF)", value=False)
            submitted_upload = st.form_submit_button("Zapisz i zaindeksuj", type="primary")

        if submitted_upload:
            st.session_state.pop("curator_warnings", None)
            if pdf_file is None:
                st.warning("Wybierz plik PDF.")
            else:
                with st.spinner("Przetwarzanie pliku..."):
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        tmp_path = Path(tmp_dir) / pdf_file.name
                        tmp_path.write_bytes(pdf_file.getvalue())
                        extra_kwargs: dict[str, Any] = {}
                        if material_course:
                            sig_target = (
                                add_material if mode == "Dodaj nowy" else update_material
                            )
                            if "course_id" in inspect.signature(sig_target).parameters:
                                extra_kwargs["course_id"] = material_course

                        if mode == "Dodaj nowy":
                            res = add_material(
                                source_pdf=tmp_path,
                                doc_type=doc_type,
                                use_gemini_ocr=use_ocr,
                                **extra_kwargs,
                            )
                            st.session_state["curator_warnings"] = res.get("similar_tasks", [])
                            _set_flash(
                                "success",
                                f"Dodano `{pdf_file.name}` do `pending/` "
                                f"(fragmentów: {res['chunks_indexed']}).",
                            )
                        else:
                            updated = update_material(
                                tmp_path,
                                doc_type=doc_type,
                                use_gemini_ocr=use_ocr,
                                **extra_kwargs,
                            )
                            _set_flash("success", f"Zaktualizowano `{updated.name}`.")
                st.rerun()

    warnings = st.session_state.get("curator_warnings") or []
    if warnings:
        lines = ["**Wykryto podobne zadania w bazie:**"]
        for item in warnings:
            new_id = item.get("new_task_id", "?")
            for match in item.get("matches", []):
                lines.append(
                    f"- `{new_id}` ↔ `{match.get('task_id')}` "
                    f"({match.get('source_file')}, {match.get('relation')}, "
                    f"podobieństwo: {match.get('similarity')})"
                )
        st.warning("\n".join(lines))

    st.divider()
    materials = list_materials()
    if not materials:
        st.info("Brak plików w bazie materiałów.")
        return

    for item in materials:
        filename = item["filename"]
        item_type: DocType = item["doc_type"]  # type: ignore[assignment]
        status = item["status"]
        item_key = f"{status}_{item_type}_{filename}"

        with st.container(border=True):
            c_name, c_type, c_status, c_action, c_delete = st.columns([4, 2, 1.4, 1.8, 1.2])
            c_name.markdown(f"**{filename}**")
            c_type.caption(DOC_TYPE_LABELS.get(item_type, item_type))

            if status == "approved":
                c_status.markdown(":green[approved]")
                withdraw_ocr = c_action.checkbox(
                    "OCR",
                    value=False,
                    key=f"withdraw_ocr_{item_key}",
                )
                if c_action.button(
                    "Wycofaj",
                    key=f"withdraw_{item_key}",
                    use_container_width=True,
                ):
                    st.session_state.pop("curator_warnings", None)
                    with st.spinner("Wycofywanie..."):
                        _call_curator_with_ocr(
                            withdraw_material,
                            withdraw_ocr,
                            filename=filename,
                            doc_type=item_type,
                            delete_file=False,
                        )
                    _set_flash("warning", f"Wycofano `{filename}` do `pending/`.")
                    st.rerun()
            else:
                c_status.markdown(":orange[pending]")
                approve_ocr = c_action.checkbox(
                    "OCR",
                    value=False,
                    key=f"approve_ocr_{item_key}",
                )
                if c_action.button(
                    "Zatwierdź",
                    key=f"approve_{item_key}",
                    type="primary",
                    use_container_width=True,
                ):
                    st.session_state.pop("curator_warnings", None)
                    with st.spinner("Zatwierdzanie..."):
                        _call_curator_with_ocr(
                            approve_material,
                            approve_ocr,
                            filename=filename,
                            doc_type=item_type,
                        )
                    _set_flash("success", f"Zatwierdzono `{filename}`.")
                    st.rerun()

            if c_delete.button(
                "Usuń",
                key=f"delete_{item_key}",
                use_container_width=True,
            ):
                st.session_state["pending_delete_key"] = item_key
                st.rerun()

            if st.session_state.get("pending_delete_key") == item_key:
                st.warning(f"Na pewno usunąć plik `{filename}` z dysku i bazy?")
                confirm_col, cancel_col = st.columns([1, 1])
                if confirm_col.button("Potwierdź usunięcie", key=f"confirm_del_{item_key}"):
                    st.session_state.pop("curator_warnings", None)
                    st.session_state.pop("pending_delete_key", None)
                    with st.spinner("Usuwanie..."):
                        withdraw_material(
                            filename=filename,
                            doc_type=item_type,
                            delete_file=True,
                        )
                    _set_flash("warning", f"Usunięto `{filename}`.")
                    st.rerun()
                if cancel_col.button("Anuluj", key=f"cancel_del_{item_key}"):
                    st.session_state.pop("pending_delete_key", None)
                    st.rerun()


def render_fipa_log_tab(graph: Any, session_id: str, course_id: str) -> None:
    st.subheader("Log komunikacji FIPA ACL")
    snapshot = graph.get_state(get_config(session_id, course_id or None))
    acl_log = (snapshot.values or {}).get("acl_log") or []

    if not acl_log:
        st.info("Brak komunikatów w tej sesji.")
        return

    messages = [
        msg.model_dump(mode="json") if hasattr(msg, "model_dump") else dict(msg)
        for msg in acl_log
    ]

    senders = sorted({str(m.get("sender", "")) for m in messages if m.get("sender")})
    performatives = sorted(
        {str(m.get("performative", "")) for m in messages if m.get("performative")}
    )

    col_s, col_p = st.columns(2)
    selected_senders = (
        col_s.multiselect("Nadawca", options=senders, default=senders) if senders else []
    )
    selected_perfs = (
        col_p.multiselect("Performative", options=performatives, default=performatives)
        if performatives
        else []
    )

    active_senders = set(selected_senders) if selected_senders else set(senders)
    active_perfs = set(selected_perfs) if selected_perfs else set(performatives)

    filtered = [
        m
        for m in messages
        if str(m.get("sender", "")) in active_senders
        and str(m.get("performative", "")) in active_perfs
    ]

    col_cnt, col_exp, col_dl = st.columns([3, 1.4, 1.6])
    col_cnt.caption(f"Komunikaty: {len(filtered)} / {len(messages)}")
    expand_all = col_exp.checkbox("Rozwiń wszystkie", value=False)
    col_dl.download_button(
        "Pobierz JSON",
        data=json.dumps(filtered, ensure_ascii=False, indent=2),
        file_name=f"fipa_acl_{session_id}.json",
        mime="application/json",
        use_container_width=True,
    )

    for idx, msg in enumerate(filtered, start=1):
        title = (
            f"#{idx} | {msg.get('performative')} | "
            f"{msg.get('sender')} → {msg.get('receiver')} ({msg.get('protocol')})"
        )
        with st.expander(title, expanded=expand_all):
            st.code(json.dumps(msg, ensure_ascii=False, indent=2), language="json")


def main() -> None:
    graph, workflow_warning = load_graph()
    if workflow_warning:
        st.warning(workflow_warning)

    session_id, course_id = render_sidebar(graph)

    tab_chat, tab_curator, tab_fipa = st.tabs(
        ["Asystent", "Baza materiałów", "Logi FIPA ACL"]
    )

    with tab_chat:
        render_student_tab(graph, session_id, course_id)
    with tab_curator:
        render_curator_tab(course_id)
    with tab_fipa:
        render_fipa_log_tab(graph, session_id, course_id)


if __name__ == "__main__":
    main()