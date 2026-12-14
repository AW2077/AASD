import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_OCR_MODEL = os.getenv("GEMINI_OCR_MODEL")
GROQ_TEXT_MODEL = os.getenv("GROQ_TEXT_MODEL")

MAX_REJECTIONS = 3
MAX_HINT_REPEATS = 3

CHROMA_DIR = Path("data/chroma_db")
CHECKPOINT_DB = Path("data/checkpoints.sqlite")
