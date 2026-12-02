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

### Kolejne uruchomienia

Wystarczy aktywować środowisko (`source .venv/bin/activate`, na Windows
`.venv\Scripts\Activate.ps1`). Wyjście z venv: `deactivate`.
Po zmianie `requirements.txt` uruchom ponownie `pip install -r requirements.txt`.

## Podział modeli (darmowe limity API)

| Zadanie | Dostawca | Domyślny model | Zmienna w `.env` |
|---|---|---|---|
| OCR zdjęć (tylko `InterfaceAgent`) | Google Gemini | `gemini-3.5-flash-lite` | `GEMINI_OCR_MODEL` |
| Diagnoza, wskazówki, weryfikacja | Groq | `openai/gpt-oss-120b` | `GROQ_TEXT_MODEL` |

Zasady:

- Gemini używamy wyłącznie do OCR. Dalej w grafie przekazywany jest już tylko tekst.
- Nazwy modeli czytamy ze zmiennych środowiskowych, bez wpisywania ich na sztywno w kodzie.
- Dostępność modeli i limity się zmieniają. Aktualne wartości:
  [Gemini](https://ai.google.dev/gemini-api/docs/pricing),
  [limity Groq](https://console.groq.com/docs/rate-limits),
  [wycofywane modele Groq](https://console.groq.com/docs/deprecations).
- Błąd `429` oznacza przekroczenie limitu – trzeba odczekać i ponowić zapytanie.

## Interfejs

Projekt używa Streamlit (obsługa zdjęć przez `st.file_uploader`, sesje przez
`st.session_state`).
