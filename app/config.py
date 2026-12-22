import os
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
RAW = DATA / "raw"
CATALOG = DATA / "catalog.json"
QUIZ_FILE = DATA / "quiz.json"


def _get(key: str, default: str = "") -> str:
    """Đọc cấu hình: biến môi trường/.env trước, rồi tới st.secrets (Streamlit Cloud)."""
    v = os.getenv(key)
    if v:
        return v
    try:
        import streamlit as st
        return str(st.secrets.get(key, default))
    except Exception:
        return default


try:
    from dotenv import load_dotenv
    load_dotenv(BASE / ".env")
except Exception:
    pass

GEMINI_API_KEY = _get("GEMINI_API_KEY")
GEMINI_MODEL = _get("GEMINI_MODEL", "gemini-2.5-flash")
EMBED_MODEL = _get("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
ADMIN_PASSWORD = _get("ADMIN_PASSWORD", "admin123")
TOP_K = int(_get("TOP_K", "5"))
MIN_SIM = float(_get("MIN_SIM", "0.2"))


def _chroma_dir() -> str:
    d = DATA / "chroma"
    try:
        d.mkdir(parents=True, exist_ok=True)
        return str(d)
    except Exception:
        return tempfile.mkdtemp(prefix="chroma_")


CHROMA_DIR = _chroma_dir()
