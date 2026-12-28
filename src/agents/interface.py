"""Agent Pośrednik (InterfaceAgent).

Realizuje scenariusze:
- WF-1: przyjmowanie zgłoszenia (tekst lub zdjęcie), OCR przez Gemini Flash
  oraz wstrzymanie grafu przez `interrupt()` w celu potwierdzenia lub poprawy
  odczytanego tekstu przed przekazaniem do Koordynatora.
- WF-10: bezpieczna obsługa błędów OCR/API z zapisem `error` oraz `Performative.FAILURE`.
"""

import base64
import hashlib
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.errors import GraphInterrupt
from langgraph.types import interrupt

from src.config import GEMINI_OCR_MODEL
from src.schemas.fipa_acl import ACLMessage, AgentName, Performative, Protocol, acl
from src.schemas.state import GraphState

DEFAULT_OCR_MODEL = GEMINI_OCR_MODEL or "gemini-3.5-flash-lite"
ACL_CONTENT_MAX_LEN = 300

# Zapobiega podwójnemu wywołaniu OCR, gdy LangGraph wznawia ten sam węzeł po interrupt().
_OCR_CACHE: dict[tuple[str, str], str] = {}

_OCR_PROMPT = (
    "Odczytaj dokładnie treść zadania oraz ewentualne odręczne obliczenia z załączonego zdjęcia. "
    "Zwróć czysty tekst w języku polskim, zachowując wzory matematyczne w składni LaTeX ($...$). "
    "Nie rozwiązuj zadania i nie dodawaj własnych komentarzy."
)


def _preview(text: str, limit: int = ACL_CONTENT_MAX_LEN) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."


def _build_default_ocr_llm(model_name: str = DEFAULT_OCR_MODEL) -> BaseChatModel:
    """Tworzy domyślną instancję modelu Gemini do OCR zdjęć."""
    return ChatGoogleGenerativeAI(model=model_name, temperature=0)


def extract_text_from_image(
    image_bytes: bytes,
    mime_type: str = "image/png",
    llm: BaseChatModel | None = None,
) -> str:
    """Wykonuje OCR zdjęcia zadania/próby przy użyciu modelu multimodalnego Gemini."""
    ocr_llm = llm or _build_default_ocr_llm()
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")
    message = HumanMessage(
        content=[
            {"type": "text", "text": _OCR_PROMPT},
            {
                "type": "media",
                "data": image_b64,
                "mime_type": mime_type,
            },
        ]
    )
    response = ocr_llm.invoke([message])
    content = response.content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", part)) if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    return str(content).strip()


def interface_node(
    state: GraphState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Węzeł LangGraph dla Agenta Pośrednika (WF-1, WF-10)."""
    configurable = (config or {}).get("configurable", {})
    new_acl: list[ACLMessage] = []

    session_id = str(state.get("session_id") or "")
    task_text = (state.get("task") or "").strip()
    attempt_text = (state.get("attempt") or "").strip()
    image_bytes = state.get("image_bytes")
    image_mime = state.get("image_mime_type") or "image/png"
    existing_ocr = state.get("recognized_text")
    next_hint_request = bool(state.get("next_hint_request", False))
    history = state.get("session_history") or []

    try:
        # --- WF-1: Obsługa zdjęcia (OCR raz + interrupt potwierdzenia przez studenta) ---
        if image_bytes or (existing_ocr is not None and not task_text):
            cache_key: tuple[str, str] | None = None
            if image_bytes:
                img_hash = hashlib.sha256(image_bytes).hexdigest()
                cache_key = (session_id, img_hash)

            if existing_ocr is not None and str(existing_ocr).strip():
                raw_ocr_text = str(existing_ocr).strip()
            elif cache_key is not None and cache_key in _OCR_CACHE:
                raw_ocr_text = _OCR_CACHE[cache_key]
            else:
                if not image_bytes:
                    raise ValueError("Brak danych obrazu do wykonania OCR.")

                new_acl.append(
                    acl(
                        state,
                        Performative.REQUEST,
                        AgentName.STUDENT,
                        AgentName.INTERFACE,
                        action="receive_task_image",
                        protocol=Protocol.REQUEST,
                        mime_type=image_mime,
                        bytes_len=len(image_bytes),
                    )
                )

                ocr_llm: BaseChatModel | None = configurable.get("ocr_llm")
                raw_ocr_text = extract_text_from_image(
                    image_bytes=image_bytes,
                    mime_type=image_mime,
                    llm=ocr_llm,
                )
                if cache_key is not None:
                    _OCR_CACHE[cache_key] = raw_ocr_text

                new_acl.append(
                    acl(
                        state,
                        Performative.INFORM,
                        AgentName.INTERFACE,
                        AgentName.STUDENT,
                        action="confirm_picture_text",
                        protocol=Protocol.REQUEST,
                        recognized_text=_preview(raw_ocr_text),
                    )
                )

            # Wstrzymanie grafu: student potwierdza lub poprawia tekst odczytany z OCR
            confirmed_payload = interrupt(
                {
                    "agent": AgentName.INTERFACE.value,
                    "workflow": "WF-1",
                    "question": (
                        "Sprawdź i ewentualnie popraw treść odczytaną ze zdjęcia "
                        "przed rozpoczęciem diagnozy:"
                    ),
                    "recognized_text": raw_ocr_text,
                }
            )

            if cache_key is not None:
                _OCR_CACHE.pop(cache_key, None)

            if isinstance(confirmed_payload, dict):
                confirmed_task = str(confirmed_payload.get("task", raw_ocr_text)).strip()
                confirmed_attempt = str(
                    confirmed_payload.get("attempt", attempt_text)
                ).strip()
            else:
                confirmed_task = str(confirmed_payload).strip()
                confirmed_attempt = attempt_text

            if not confirmed_task:
                raise ValueError("Treść zadania po OCR nie może być pusta.")

            new_acl.append(
                acl(
                    state,
                    Performative.REQUEST,
                    AgentName.INTERFACE,
                    AgentName.COORDINATOR,
                    action="submit_task",
                    protocol=Protocol.REQUEST,
                    task=_preview(confirmed_task),
                    attempt=_preview(confirmed_attempt),
                    from_ocr=True,
                )
            )

            return {
                "task": confirmed_task,
                "recognized_text": raw_ocr_text,
                "attempt": confirmed_attempt,
                "image_bytes": None,
                "image_mime_type": None,
                "error": None,
                "acl_log": new_acl,
            }

        # --- Ścieżka tekstowa / kolejna próba / prośba o wyższy poziom wskazówki ---
        if not task_text:
            raise ValueError("Treść zadania nie może być pusta.")

        if next_hint_request:
            action_name = "request_next_hint"
        elif not history:
            action_name = "submit_task"
        else:
            action_name = "submit_attempt"

        new_acl.append(
            acl(
                state,
                Performative.REQUEST,
                AgentName.STUDENT,
                AgentName.INTERFACE,
                action=action_name,
                protocol=Protocol.REQUEST,
                task=_preview(task_text),
                attempt=_preview(attempt_text),
                next_hint_request=next_hint_request,
            )
        )
        new_acl.append(
            acl(
                state,
                Performative.REQUEST,
                AgentName.INTERFACE,
                AgentName.COORDINATOR,
                action=action_name,
                protocol=Protocol.REQUEST,
                task=_preview(task_text),
                attempt=_preview(attempt_text),
                next_hint_request=next_hint_request,
            )
        )

        return {
            "task": task_text,
            "attempt": attempt_text,
            "error": None,
            "acl_log": new_acl,
        }

    except GraphInterrupt:
        raise
    except Exception as exc:
        error_msg = f"InterfaceAgent error: {exc}"
        new_acl.append(
            acl(
                state,
                Performative.FAILURE,
                AgentName.INTERFACE,
                AgentName.COORDINATOR,
                action="interface_failed",
                protocol=Protocol.REQUEST,
                reason=error_msg,
            )
        )
        return {
            "error": error_msg,
            "acl_log": new_acl,
        }