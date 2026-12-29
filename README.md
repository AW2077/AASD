# AASD

## Konfiguracja środowiska

### 1. Pobranie repozytorium

```bash
git clone https://github.com/AW2077/AASD.git
cd AASD
```

### 2. Utworzenie i aktywacja venv

macOS / Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Windows:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Instalacja zależności

```bash
python --version  
python -m pip install --upgrade pip
pip install -r requirements.txt
pip check
```

### 4. Klucze API

macOS / Linux:

```bash
cp .env.example .env
```

Windows:

```powershell
Copy-Item .env.example .env
```

Następnie uzupełnij w `.env`:

- `GOOGLE_API_KEY` – z [Google AI Studio](https://aistudio.google.com/apikey)
- `GROQ_API_KEY` – z [konsoli Groq](https://console.groq.com/keys)

### 5. Aktywacja pre-commit (Ruff)

Po zainstalowaniu zależności uruchom jednorazowo w katalogu głównym:

```bash
pre-commit install
```

### Kolejne uruchomienia

Wystarczy aktywować środowisko (`source .venv/bin/activate`, na Windows
`.venv\Scripts\Activate.ps1`). Wyjście z venv: `deactivate`.
Po zmianie `requirements.txt` uruchom ponownie `pip install -r requirements.txt`.

## Uruchomienie `main.py`

```bash
python main.py "Oblicz pochodną funkcji f(x) = x^2 * sin(x)"   # nowa sesja
python main.py                                                 # zapyta o zadanie
python main.py --session session-1a2b3c4d                      # wznowienie sesji
```

### Scenariusze testowe

Diagnosta, Doradca i Weryfikator to na razie zaślepki sterowane słowami
w treści próby:

| Wpisz jako próbę | Ścieżka w grafie |
|---|---|
| `liczę pochodną` | wskazówka zatwierdzona |
| `nie wiem` | prośba o doprecyzowanie |
| `rozwiązane` | podsumowanie i koniec |
| `poza kursem` | błąd i koniec |
| `odrzuć` | jedno odrzucenie, potem zatwierdzenie |
| `zawsze odrzuć` | limit 3 odrzuceń, błąd i koniec |

### Graf (diagram choreografii)

```mermaid
graph TD
    START --> start_session --> handle_attempt --> analyze_attempt
    analyze_attempt -->|próba niejasna| request_clarification
    request_clarification -->|doprecyzowano| analyze_attempt
    analyze_attempt -->|rozwiązane zadanie| prepare_summary --> deliver_summary --> END
    analyze_attempt -->|brak materiałów / błąd| report_error --> deliver_error --> END
    analyze_attempt -->|wymagana wskazówka| write_hint --> verify_hint
    verify_hint -->|niezatwierdzono| write_hint
    verify_hint -->|limit odrzuceń| report_error
    verify_hint -->|zatwierdzono| forward_hint --> deliver_hint
    deliver_hint -->|kolejna próba / następna wskazówka| handle_attempt
```

Przy prośbie o następną wskazówkę węzeł `analyze_attempt` nie wywołuje
Diagnosty, tylko podnosi poziom pomocy.

## Przebieg sesji w aplikacji (`src/graph/workflow.py`)

`build_graph(checkpointer)` łączy agentów z `src/agents` w graf używany przez interfejs Streamlit.
Jedno wywołanie grafu to jedna tura: próba studenta albo prośba o dalszą pomoc.

```mermaid
graph TD
    START --> interface
    interface -->|nowa próba| diagnosis
    interface -->|dalsza pomoc| plan_hint
    interface -->|błąd| END
    diagnosis -->|rozwiązane| summarize --> deliver_summary --> END
    diagnosis -->|wymagana wskazówka| plan_hint --> tutor --> verifier
    verifier -->|zatwierdzono| forward_hint --> deliver_hint --> END
    verifier -->|odrzucono| count_rejection --> tutor
    count_rejection -->|limit odrzuceń| deliver_error --> END
```

Błąd w węzłach `diagnosis`, `plan_hint`, `tutor`, `verifier` i `summarize` także prowadzi do `deliver_error`.

Zasady Koordynatora (`src/agents/coordinator.py`):

- nowy błąd studenta ustawia poziom 1, a powtórzony błąd zachowuje bieżący poziom,
- poziom rośnie tylko po kliknięciu „Więcej pomocy”, maksymalnie do 3 (do 2, gdy zadanie nie ma wzorca rozwiązania),
- na najwyższym poziomie student może poprosić jeszcze o `MAX_HINT_REPEATS` wskazówek,
- szkic odrzucony `MAX_REJECTIONS` razy kończy turę komunikatem o błędzie,
- nieudana tura nie zużywa poziomu ani limitu wskazówek.

Doradca i Weryfikator (`src/agents/tutor.py`, `src/agents/verifier.py`):

- Doradca opiera wskazówkę na dosłownym fragmencie materiału (`supporting_quote`); gdy żaden fragment nie pasuje, kończy turę komunikatem zamiast cytować coś na siłę,
- przy poprawce po odrzuceniu Doradca korzysta z już pobranych fragmentów i pomija te, które Weryfikator odrzucił,
- Weryfikator najpierw wskazuje zdanie ze źródła potwierdzające wskazówkę, a potem sprawdza kierunek celu zadania, poprawność definicji, pokrycie podpunktów i to, czy wskazówka nie powtarza poprzednich,
- decyzję o zatwierdzeniu podejmuje kod: wskazówka przechodzi tylko wtedy, gdy wszystkie kontrole są pozytywne i nie zawiera liczb ze wzorca rozwiązania,
- błędy API (np. limit zapytań na Groq) są ponawiane, a student widzi krótki komunikat po polsku; szczegóły trafiają do logu ACL.

## Podział modeli (darmowe limity API)

| Zadanie | Dostawca | Domyślny model | Zmienna w `.env` |
|---|---|---|---|
| OCR zdjęć (tylko `InterfaceAgent`) | Google Gemini | `gemini-3.5-flash-lite` | `GEMINI_OCR_MODEL` |
| Diagnoza, wskazówki, weryfikacja | Groq | `openai/gpt-oss-120b` | `GROQ_TEXT_MODEL` |

## Interfejs

Projekt używa Streamlit (obsługa zdjęć przez `st.file_uploader`, sesje przez
`st.session_state`).

## Testowanie

Testy używają `pytest`. 
Testy jednostkowe i integracyjny działają bez kluczy API (mock LLM), a baza wiedzy to tymczasowa kolekcja ChromaDB tworzona w `tmp_path`.

```bash
pytest tests -q -m "not llm" --ignore=tests/test_diagnosis_groq_live.py   # wszystkie testy offline
pytest tests/test_tutor_agent.py -q                          # jeden plik
pytest tests -q -k "wf10"                                    # wybrane scenariusze
pytest tests -x -q                                           # zatrzymanie na pierwszym błędzie
```

### Testy jednostkowe

| Plik | Co sprawdza |
|---|---|
| `tests/test_curator_real_materials.py` | Podział PDF na zadania, wykrywanie wariantów, cykl pending -> approved -> withdraw (WF-11) |
| `tests/test_kb_safety.py` | Izolacja dostępu: `TutorAgent` nie czyta `reference_solution`, pliki pending są niewidoczne (WF-4, WF-11) |
| `tests/test_diagnosis_agent.py` | Diagnosta: `same` / `variant` / `none`, `interrupt()` i wznowienie, brak wycieku wzorca, awarie API (WF-2, WF-3, WF-4, WF-10) |
| `tests/test_tutor_agent.py` | Doradca: wskazówki na poziomach 1–3, cytaty z metadanych materiałów, blokada poziomu 3 bez wzorca, brak pasujących materiałów, poprawka po odrzuceniu bez ponownego wyszukiwania, filtr pojęć w podsumowaniu, awarie API (WF-4, WF-5, WF-9, WF-10) |
| `tests/test_verifier_agent.py` | Weryfikator: akceptacja i odrzucenie, kontrola cytatów, dowodu ze źródła i liczb ze wzorca, powtórzone wskazówki, warianty zadań, brak zmiany `rejection_count`, awarie API (WF-6, WF-7, WF-8, WF-10) |
| `tests/test_coordinator.py` | Koordynator: poziomy pomocy, limity wskazówek i odrzuceń, historia sesji, komunikaty o błędach (WF-5, WF-7, WF-8, WF-10) |

### Test integracyjny

`tests/test_agents_integration.py` łączy prawdziwe węzły Diagnosty, Doradcy i Weryfikatora w jednym grafie LangGraph (z `MemorySaver`). Test sprawdza komunikację między agentami:
<!-- todo: do doopracowania przez osobe 3 -->

- kolejność i adresatów komunikatów FIPA ACL w `state["acl_log"]` (`PROPOSE`, `ACCEPT_PROPOSAL`, `REJECT_PROPOSAL`, `INFORM`, `FAILURE`),
- pętlę odrzucenie -> poprawka (uwagi Weryfikatora trafiają do promptu Doradcy) i eskalację po `MAX_REJECTIONS`,
- brak wycieku wzorca rozwiązania do stanu, logu ACL i promptu Doradcy (WF-4),
- doprecyzowanie przez `interrupt()` i wznowienie przez `Command(resume=...)` (WF-3),
- blokadę poziomu 3 bez wzorca, ścieżkę `solved` -> podsumowanie (WF-9),
- awarię LLM w każdym z trzech agentów (WF-10).

`tests/test_workflow.py` sprawdza pełny graf sesji w wielu turach: od pierwszej wskazówki do podsumowania, limity, doprecyzowanie, powrót po awarii i wznowienie sesji z SQLite.

### Testy na prawdziwym API (opcjonalne)

`tests/test_diagnosis_groq_live.py` (Diagnosta) i `tests/test_tutor_verifier_groq_live.py` (Doradca + Weryfikator) wywołują Groq i wymagają `GROQ_API_KEY` w `.env`. Używają własnej tymczasowej bazy, więc nie wymagają zbudowanego `data/chroma_db/`.

```bash
pytest tests/test_diagnosis_groq_live.py -q
pytest tests/test_tutor_verifier_groq_live.py -q -s   # -s pokazuje wygenerowane wskazówki
```

## Formatowanie i jakość kodu (Ruff)

Projekt używa narzędzia **Ruff** (konfiguracja w `pyproject.toml`) oraz hooków **pre-commit** (`.pre-commit-config.yaml`).

Ręczne uruchomienie przed commitem lub PR:

```bash
ruff check --fix src tests   # linter i sortowanie importów
ruff format src tests        # formatowanie kodu
pre-commit run --all-files   # uruchomienie wszystkich hooków na całym repozytorium
```

## Uruchomienie aplikacji (Streamlit)

1. Zsynchronizuj lokalną bazę wiedzy (ChromaDB) z materiałami PDF:
   ```bash
   python -m src.knowledge_base.curator
   ```

2. Uruchom interfejs użytkownika:
   ```bash
   python -m streamlit run src/ui/app.py
   ```

### Funkcjonalności interfejsu
* **Asystent** – wprowadzanie zadania tekstem lub ze zdjęcia (OCR przez Gemini z potwierdzeniem treści), przesyłanie kolejnych prób rozwiązania, prośba o głębszą wskazówkę, pętla doprecyzowania oraz wznawianie sesji po `session_id` (SQLite).
* **Baza materiałów** – dodawanie, aktualizacja, zatwierdzanie (`pending` → `approved`), wycofywanie oraz usuwanie plików PDF z automatycznym wykrywaniem duplikatów/wariantów i synchronizacją ChromaDB.
* **Logi FIPA ACL** – podgląd i filtrowanie kopert komunikacyjnych wymienianych między agentami w bieżącej sesji.
