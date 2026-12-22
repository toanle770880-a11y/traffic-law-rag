import re
import json
import unicodedata
from functools import lru_cache
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .config import RAW, CATALOG
from .textfix import build_vocab, fix_text

DIEU_RE = re.compile(r"(?m)^\s*(Điều\s+\d+[a-z]?)\s*\.\s*(.*)$")
KHOAN_RE = re.compile(r"(?m)^(?=[ \t]*\d+\.\s)")
DIEM_RE = re.compile(r"(?m)^(?=[ \t]*[a-zđ]\)\s)")
NOISE_RE = re.compile(r"(?m)^.*(CÔNG BÁO/Số|Nội dung này đã được sửa đổi|Bạn cần Đăng nhập|^cao để xem chi tiết).*$\n?")
splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)


def read_raw(path: Path) -> str:
    """Đọc .txt cùng tên nếu có, nếu không thì trích chữ từ PDF."""
    txt = path.with_suffix(".txt")
    if path.suffix.lower() == ".txt":
        txt = path
    if txt.exists():
        return txt.read_text(encoding="utf-8")
    from pypdf import PdfReader
    return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)


@lru_cache(maxsize=1)
def _vocabs():
    """Từ điển dựng từ các văn bản sạch, dùng để nối lại chữ bị PDF tách (vd 'ng ười')."""
    clean, allt = [], []
    if CATALOG.exists():
        for it in json.loads(CATALOG.read_text(encoding="utf-8")):
            f = RAW / it["file"]
            if not f.exists():
                continue
            t = read_raw(f)
            allt.append(t)
            if not it.get("fix_spacing"):
                clean.append(t)
    return build_vocab(*clean), build_vocab(*clean, *allt)


def extract_text(path: Path, fix_spacing: bool = False) -> str:
    text = unicodedata.normalize("NFC", read_raw(path))
    if fix_spacing:
        vc, va = _vocabs()
        text = fix_text(text, vc, va)
    text = NOISE_RE.sub("", text)
    return re.sub(r"[ \t]+", " ", text)


def split_by_dieu(text: str):
    ms = list(DIEU_RE.finditer(text))
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        out.append((m.group(1).strip(), m.group(2).strip(), text[m.start():end].strip()))
    return out


def target_dieu(tieu_de: str) -> str:
    nums = re.findall(r"Điều\s+(\d+)", tieu_de)
    return nums[-1] if nums else ""


def split_dieu_body(body: str, max_len: int = 1200) -> list[str]:
    """Mỗi điểm là một đoạn, luôn kèm câu dẫn (mức phạt) của đúng khoản chứa nó."""
    blocks = [x.strip() for x in KHOAN_RE.split(body) if x.strip()]
    if len(blocks) > 1 and not re.match(r"\d+\.\s", blocks[0]):
        if blocks[0].startswith("Điều") and len(blocks[0]) < 300:
            blocks = blocks[1:]  # chỉ là tiêu đề, đã có trong header

    out = []
    for block in blocks:
        lead, *diems = [x.strip() for x in DIEM_RE.split(block) if x.strip()]
        for piece in diems or [lead]:
            prefix = f"{lead}\n" if diems else ""
            parts = splitter.split_text(piece) if len(piece) > max_len else [piece]
            out.extend(prefix + p for p in parts)
    return out


def build_docs(path: Path, meta: dict):
    goc = meta.get("sua_doi_goc", "")
    docs = []
    for so_dieu, tieu_de, body in split_by_dieu(extract_text(path, meta.get("fix_spacing", False))):
        td = target_dieu(tieu_de) if goc else ""
        note = f" (sửa đổi Điều {td} của văn bản {goc})" if td else (f" (sửa đổi văn bản {goc})" if goc else "")
        header = f"[{meta['ten']} - {meta['so_hieu']} - {so_dieu}. {tieu_de}{note}]\n"
        parts = split_dieu_body(body, max_len=1200)
        for j, part in enumerate(parts):
            docs.append(Document(page_content=header + part, metadata={
                "file": path.name, "so_hieu": meta["so_hieu"], "ten": meta["ten"],
                "dieu": so_dieu, "tieu_de": tieu_de, "phan": j,
                "tinh_trang": meta.get("tinh_trang", "con_hieu_luc"),
                "hieu_luc_tu": meta.get("hieu_luc_tu", ""),
                "sua_doi_goc": goc, "sua_doi_dieu": td,
            }))
    return docs


def ingest_pdf(path: Path, meta: dict) -> int:
    from .vectorstore import get_vs
    vs = get_vs()
    docs = build_docs(path, meta)
    if not docs:
        raise ValueError("Không tách được Điều nào. File có thể là ảnh quét (cần OCR) hoặc sai định dạng.")
    try:
        vs.delete(where={"file": path.name})
    except Exception as exc:
        print(f"[WARN] Không xóa được vector cũ của {path.name}: {exc}")
    vs.add_documents(docs)
    return len(docs)


def ingest_all() -> list[str]:
    msgs = []
    for item in json.loads(CATALOG.read_text(encoding="utf-8")):
        f = RAW / item["file"]
        if not f.exists():
            msgs.append(f"THIẾU FILE: {f.name}")
            continue
        msgs.append(f"OK {item['so_hieu']} ({item['file']}): {ingest_pdf(f, item)} đoạn")
    return msgs


if __name__ == "__main__":
    print("\n".join(ingest_all()))