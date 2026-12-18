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

Plik `.env` jest w `.gitignore` – nie dodawaj go do repozytorium.
W kodzie zmienne wczytuje się przez:

```python
from dotenv import load_dotenv

load_dotenv()
```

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

## Podział modeli (darmowe limity API)

| Zadanie | Dostawca | Domyślny model | Zmienna w `.env` |
|---|---|---|---|
| OCR zdjęć (tylko `InterfaceAgent`) | Google Gemini | `gemini-3.5-flash-lite` | `GEMINI_OCR_MODEL` |
| Diagnoza, wskazówki, weryfikacja | Groq | `openai/gpt-oss-120b` | `GROQ_TEXT_MODEL` |

## Interfejs

Projekt używa Streamlit (obsługa zdjęć przez `st.file_uploader`, sesje przez
`st.session_state`).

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
