"""Modele Pydantic dla ``with_structured_output`` agentów LLM.

Opisy pól trafiają do schematu przekazywanego modelowi, dlatego są pisane
jako instrukcje dla LLM.
"""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

HelpLevel = Literal[1, 2, 3]
"""Poziom pomocy: 1 – naprowadzenie, 2 – konkretna wskazówka, 3 – szczegółowe wsparcie."""

AttemptStatus = Literal["new_issue", "same_issue", "unclear", "solved"]
"""Status próby względem poprzedniej diagnozy; z niego Coordinator wylicza help_level."""

TaskMatch = Literal["same", "variant", "none"]
"""Dopasowanie zadania studenta do banku zadań."""

DocType = Literal["material", "task", "reference_solution"]
"""Typ dokumentu w bazie wiedzy (metadana ``doc_type`` w ChromaDB)."""


class Citation(BaseModel):
    """Źródło z bazy wiedzy; pola odpowiadają metadanym ChromaDB."""

    source_file: str = Field(description="Nazwa pliku źródłowego materiału.")
    slide_or_page: str = Field(description="Numer slajdu lub strony w pliku źródłowym.")


class DiagnosisResult(BaseModel):
    """Wynik DiagnosisAgent (WF-2, WF-3)."""

    task_match: TaskMatch = Field(description="Czy zadanie to to samo zadanie z banku ('same'), jego wariant ('variant'), czy brak dopasowania ('none').")
    matched_task_id: str | None = Field(default=None, description="task_id dopasowanego zadania z banku; null gdy task_match='none'.")
    attempt_status: AttemptStatus = Field(
        description="'solved' gdy rozwiązanie jest poprawne; 'same_issue' gdy błąd jest ten sam co w poprzedniej diagnozie; w przeciwnym razie 'new_issue'."
    )
    error_location: str | None = Field(default=None, description="Miejsce błędu w rozwiązaniu studenta (krok, linia, fragment).")
    error_description: str | None = Field(default=None, description="Krótki opis błędu – bez podawania poprawnego wyniku.")
    needs_clarification: bool = Field(default=False, description="True, jeśli bez dodatkowych informacji od studenta nie da się postawić diagnozy.")
    clarification_question: str | None = Field(default=None, description="Pytanie doprecyzowujące do studenta; wymagane gdy needs_clarification=true.")

    @model_validator(mode="after")
    def _check_consistency(self) -> "DiagnosisResult":
        if self.needs_clarification and not self.clarification_question:
            raise ValueError("clarification_question is required when needs_clarification is true")
        if self.task_match == "none":
            self.matched_task_id = None
        return self


class HintDraft(BaseModel):
    """Szkic wskazówki TutorAgent (WF-4, WF-5) – propose do VerifierAgent."""

    level: HelpLevel = Field(description="Poziom pomocy, na którym wygenerowano wskazówkę.")
    text: str = Field(description="Jedna wskazówka dla studenta; nie może zawierać gotowego rozwiązania ani wyniku.")
    citations: list[Citation] = Field(min_length=1, description="Co najmniej jedno źródło (plik + slajd/strona) z zatwierdzonych materiałów.")
    supporting_quote: str | None = Field(default=None, description="Dosłowny wycinek z cytowanego materiału, którego zastosowaniem jest wskazówka.")


class VerificationResult(BaseModel):
    """Ocena szkicu przez VerifierAgent (WF-6, WF-7)."""

    approved: bool = Field(description="True, jeśli wskazówka jest zgodna z materiałami i nie zdradza rozwiązania.")
    reveals_solution: bool = Field(description="True, jeśli wskazówka zdradza wynik lub gotowe rozwiązanie.")
    consistent_with_materials: bool = Field(description="True, jeśli wskazówka jest zgodna z cytowanymi materiałami.")
    review_notes: str | None = Field(default=None, description="Uwagi dla TutorAgent do poprawy; wymagane przy odrzuceniu.")

    @model_validator(mode="after")
    def _check_consistency(self) -> "VerificationResult":
        if self.approved and (self.reveals_solution or not self.consistent_with_materials):
            raise ValueError("hint cannot be approved if it reveals the solution or contradicts materials")
        if not self.approved and not self.review_notes:
            raise ValueError("review_notes are required when the hint is rejected")
        return self

    @property
    def performative(self) -> Literal["accept-proposal", "reject-proposal"]:
        return "accept-proposal" if self.approved else "reject-proposal"


class SessionSummary(BaseModel):
    """Podsumowanie sesji po rozwiązaniu zadania (WF-9)."""

    summary: str = Field(description="Krótkie podsumowanie przebiegu sesji i popełnionych błędów.")
    key_concepts: list[str] = Field(default_factory=list, description="Pojęcia z materiałów, które student powinien powtórzyć.")
