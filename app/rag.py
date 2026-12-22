import math
import re
from collections import Counter

from google import genai
from google.genai import types
from langchain_core.documents import Document
from .config import GEMINI_API_KEY, GEMINI_MODEL, TOP_K, MIN_SIM
from .vectorstore import get_vs

SYSTEM = """Bạn là trợ lý tra cứu pháp luật giao thông đường bộ Việt Nam.
QUY TẮC BẮT BUỘC:
1. Chỉ trả lời dựa trên phần NGỮ CẢNH được cung cấp. Không dùng kiến thức ngoài, không bịa điều luật hay mức phạt.
2. Luôn nêu rõ căn cứ: số hiệu văn bản, Điều, Khoản, Điểm (nếu có trong ngữ cảnh).
3. Nếu ngữ cảnh không đủ để trả lời, nói rõ: "Chưa đủ căn cứ trong dữ liệu hiện có để trả lời" và gợi ý người dùng hỏi cụ thể hơn.
4. Đây chỉ là thông tin tham khảo, không kết luận ai đó vi phạm hay không.
5. Trả lời bằng tiếng Việt, ngắn gọn, rõ ràng.
6. Nếu có đoạn thuộc văn bản sửa đổi (ghi "sửa đổi Điều ... của văn bản ..."), ưu tiên nội dung sửa đổi và nêu rõ văn bản sửa đổi."""

_client = None


def client():
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError("Thiếu GEMINI_API_KEY (trong .env hoặc Secrets).")
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def tokens(text: str) -> list[str]:
    """Từ đơn + cặp từ liền nhau (tiếng Việt: 'mũ bảo', 'bảo hiểm')."""
    w = re.findall(r"\w+", text.lower())
    return w + [f"{x}_{y}" for x, y in zip(w, w[1:])]


def bm25(query: str, texts: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    docs = [Counter(tokens(t)) for t in texts]
    lens = [sum(d.values()) for d in docs]
    avg = sum(lens) / max(len(lens), 1)
    scores = [0.0] * len(docs)
    for term in set(tokens(query)):
        df = sum(term in d for d in docs)
        if not df:
            continue
        idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        for i, d in enumerate(docs):
            tf = d[term]
            scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lens[i] / avg))
    return scores


def retrieve(query: str, k: int = TOP_K, use_filter: bool = True):
    """Kết hợp tìm theo ngữ nghĩa (vector) và theo từ khóa (BM25) bằng RRF."""
    flt = {"tinh_trang": "con_hieu_luc"} if use_filter else None
    vs = get_vs()
    total = len(vs.get(where=flt, include=[])["ids"])
    if not total:
        return []
    res = vs.similarity_search_with_score(query, k=total, filter=flt)
    if 1 - res[0][1] < MIN_SIM:
        return []

    # Người dùng nói "xe máy", văn bản luật ghi "xe mô tô, xe gắn máy"
    q = query.lower()
    if "xe máy" in q:
        q += " xe mô tô, xe gắn máy"
    kw = bm25(q, [d.page_content for d, _ in res])

    score = [1 / (60 + rank) for rank in range(len(res))]
    for rank, i in enumerate(sorted(range(len(res)), key=lambda i: -kw[i])):
        if kw[i] > 0:
            score[i] += 1 / (60 + rank)
    best = sorted(range(len(res)), key=lambda i: -score[i])[:k]
    return [(res[i][0], 1 - res[i][1]) for i in best]


def expand_amendments(hits):
    """Với đoạn thuộc văn bản gốc, lấy thêm đoạn của văn bản sửa đổi nhắm vào cùng Điều."""
    vs = get_vs()
    extra, seen = [], {d.page_content for d, _ in hits}
    for d, s in hits:
        so_dieu = d.metadata["dieu"].split()[-1]
        res = vs.get(where={"$and": [
            {"sua_doi_goc": {"$eq": d.metadata["so_hieu"]}},
            {"sua_doi_dieu": {"$eq": so_dieu}},
            {"tinh_trang": {"$eq": "con_hieu_luc"}},
        ]})
        for text, meta in zip(res["documents"], res["metadatas"]):
            if text not in seen:
                seen.add(text)
                extra.append((Document(page_content=text, metadata=meta), s))
    return hits + extra


def format_context(hits):
    return "\n\n---\n\n".join(d.page_content for d, _ in hits)


def sources_of(hits):
    seen, out = set(), []
    for d, s in hits:
        key = (d.metadata["so_hieu"], d.metadata["dieu"])
        if key in seen:
            continue
        seen.add(key)
        out.append({"so_hieu": d.metadata["so_hieu"], "dieu": d.metadata["dieu"],
                    "tieu_de": d.metadata.get("tieu_de", ""), "score": round(s, 3),
                    "trich_doan": d.page_content[:400]})
    return out


NO_BASIS = ("Chưa đủ căn cứ trong dữ liệu hiện có để trả lời câu hỏi này. "
            "Bạn hãy thử hỏi cụ thể hơn về quy tắc giao thông hoặc mức xử phạt.")


def answer(question: str, history: list | None = None):
    hits = retrieve(question)
    if not hits:
        return {"answer": NO_BASIS, "sources": []}
    hits = expand_amendments(hits)
    contents = []
    for m in (history or [])[-6:]:
        role = "user" if m.get("role") == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part(text=m.get("text", ""))]))
    prompt = f"NGỮ CẢNH:\n{format_context(hits)}\n\nCÂU HỎI: {question}"
    contents.append(types.Content(role="user", parts=[types.Part(text=prompt)]))
    resp = client().models.generate_content(
        model=GEMINI_MODEL, contents=contents,
        config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.2))
    return {"answer": resp.text, "sources": sources_of(hits)}


VISION_SYSTEM = (
    "Bạn là trợ lý nhận diện báo hiệu đường bộ Việt Nam theo QCVN 41:2024/BGTVT. "
    "Trả lời ngắn gọn, đúng trọng tâm theo đúng 3 dòng sau, không lan man quy định khung "
    "(hiệu lực, phạm vi chung) trừ khi người dùng hỏi rõ:\n"
    "- Biển báo: <Mã biển - Tên chính xác> (chỉ chốt 1 biển khớp nhất, không gộp 'hoặc' ở dòng đầu).\n"
    "- Ý nghĩa: <1 câu nêu điều cấm/chỉ dẫn trực tiếp>.\n"
    "- Lưu ý: <1 câu ngắn về đối tượng áp dụng hoặc mức phạt nếu có trong ngữ cảnh; "
    "không có thì ghi 'Không có trong ngữ cảnh'>."
)


def analyze_image(image_bytes: bytes, mime: str, note: str = ""):
    img = types.Part.from_bytes(data=image_bytes, mime_type=mime)
    desc = (
        client()
        .models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                img,
                "Mô tả ngắn gọn (1-2 câu) biển báo hoặc tình huống giao thông trong ảnh. "
                "Nếu ảnh quá mờ/thiếu sáng không đọc được, trả lời đúng một từ: KHONG_RO.",
            ],
        )
        .text
        or ""
    ).strip()
    if "KHONG_RO" in desc or not desc:
        return {
            "answer": "Ảnh chưa đủ rõ để phân tích. Bạn hãy tải ảnh sáng và nét hơn.",
            "sources": [],
            "description": "",
        }

    note_clean = (note or "").strip()
    ask_detail = any(k in note_clean.lower() for k in ("phạt", "hiệu lực", "phạm vi", "mức tiền", "điều khoản"))

    query = f"{desc} {note_clean}".strip()
    hits = expand_amendments(retrieve(query))
    top_hits = hits if ask_detail else hits[:3]

    active_system = SYSTEM if ask_detail else VISION_SYSTEM
    prompt = (
        f"Mô tả ảnh: {desc}\n"
        f"Ghi chú người dùng: {note_clean or 'biển gì đây'}\n\n"
        f"NGỮ CẢNH LUẬT:\n{format_context(top_hits)}\n\n"
        + (
            "Hãy giải thích ý nghĩa biển báo/tình huống trong ảnh và nêu quy định liên quan trong ngữ cảnh. "
            if ask_detail
            else "Hãy trả lời đúng trọng tâm tên/mã biển và ý nghĩa theo cấu trúc 3 dòng đã quy định. "
        )
        + "Chỉ là phân tích tham khảo từ một ảnh tĩnh, không kết luận vi phạm. "
        "Nếu ngữ cảnh không có quy định liên quan, hãy nói rõ chưa đủ căn cứ."
    )

    resp = client().models.generate_content(
        model=GEMINI_MODEL,
        contents=[img, prompt],
        config=types.GenerateContentConfig(
            system_instruction=active_system,
            temperature=0.2,
        ),
    )
    return {"answer": resp.text, "sources": sources_of(top_hits), "description": desc}