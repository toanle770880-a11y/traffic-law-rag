# -*- coding: utf-8 -*-
# Streamlit Cloud dùng SQLite cũ, ChromaDB cần >= 3.35 -> đổi sang pysqlite3 nếu có
try:
    import pysqlite3  # noqa: F401
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except Exception:
    pass

import json
import random
from datetime import datetime

import streamlit as st

from app.config import ADMIN_PASSWORD, RAW, CATALOG, QUIZ_FILE

st.set_page_config(page_title="Trợ lý pháp luật giao thông", page_icon="🚦", layout="wide")


@st.cache_resource(show_spinner="Đang khởi tạo kho dữ liệu luật (lần đầu mất 1–3 phút)...")
def init_system():
    """Nạp văn bản vào ChromaDB nếu kho còn trống."""
    from app.vectorstore import get_vs
    from app.ingest import ingest_all
    vs = get_vs()
    if vs._collection.count() == 0:
        ingest_all()
    return vs


def need_key_msg(e: Exception) -> str:
    return f"Dịch vụ AI đang lỗi hoặc thiếu khóa API: {e}"


try:
    init_system()
except Exception as e:
    st.error(f"Không khởi tạo được kho dữ liệu: {e}")
    st.stop()

from app import rag  # noqa: E402

# ---------------- Giao diện chung ----------------
st.title("🚦 Trợ lý pháp luật giao thông đường bộ")
st.caption("Hỏi đáp có dẫn nguồn (RAG) • Nhận diện biển báo/tình huống • Ôn luyện trắc nghiệm")
st.warning("Thông tin chỉ mang tính **tham khảo**, không thay thế tư vấn pháp lý và không kết luận hành vi vi phạm.")


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"📚 Nguồn tham khảo ({len(sources)})"):
        for s in sources:
            st.markdown(f"**{s['so_hieu']} – {s['dieu']}.** {s['tieu_de']}  \n_độ tương đồng: {s['score']}_")
            st.caption(s["trich_doan"] + "…")


tab_chat, tab_img, tab_quiz, tab_admin = st.tabs(["💬 Hỏi đáp AI", "🖼️ Nhận diện hình ảnh", "📝 Trắc nghiệm", "🔐 Quản trị"])

# ---------------- Tab 1: Hỏi đáp ----------------
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    c1, c2 = st.columns([1, 6])
    if c1.button("🆕 Hội thoại mới / Xóa lịch sử"):
        st.session_state.messages = []
        st.rerun()

    for m in st.session_state.messages:
        with st.chat_message("user" if m["role"] == "user" else "assistant"):
            st.markdown(m["text"])
            show_sources(m.get("sources"))

    q = st.chat_input("Ví dụ: Không đội mũ bảo hiểm khi đi xe máy bị xử phạt thế nào?")
    if q:
        history = [{"role": m["role"], "text": m["text"]} for m in st.session_state.messages]
        st.session_state.messages.append({"role": "user", "text": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Đang tra cứu..."):
                try:
                    r = rag.answer(q, history)
                    st.markdown(r["answer"])
                    show_sources(r["sources"])
                    st.session_state.messages.append({"role": "assistant", "text": r["answer"], "sources": r["sources"]})
                except Exception as e:
                    msg = need_key_msg(e)
                    st.error(msg)
                    st.session_state.messages.append({"role": "assistant", "text": "⚠️ " + msg})

# ---------------- Tab 2: Hình ảnh ----------------
with tab_img:
    st.write("Tải ảnh biển báo hoặc tình huống giao thông (JPG/PNG, tối đa 5MB). Kết quả chỉ mang tính tham khảo.")
    f = st.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png"])
    note = st.text_input("Ghi chú thêm (không bắt buộc)")
    if f and st.button("Phân tích ảnh", type="primary"):
        data = f.getvalue()
        if len(data) > 5 * 1024 * 1024:
            st.error("Ảnh quá lớn (tối đa 5MB).")
        else:
            st.image(data, width=320)
            with st.spinner("Đang phân tích..."):
                try:
                    mime = "image/png" if f.name.lower().endswith("png") else "image/jpeg"
                    r = rag.analyze_image(data, mime, note)
                    if r.get("description"):
                        st.caption("Mô tả nhận được: " + r["description"])
                    st.markdown(r["answer"])
                    show_sources(r["sources"])
                except Exception as e:
                    st.error(need_key_msg(e))

# ---------------- Tab 3: Trắc nghiệm ----------------
with tab_quiz:
    bank = json.loads(QUIZ_FILE.read_text(encoding="utf-8"))
    n = st.slider("Số câu", 1, len(bank), min(5, len(bank)))
    if st.button("Bắt đầu làm bài"):
        st.session_state.quiz = random.sample(bank, n)
        st.session_state.quiz_done = False
        st.session_state.pop("quiz_result", None)
    if "quiz_history" not in st.session_state:
        st.session_state.quiz_history = []

    if st.session_state.get("quiz"):
        with st.form("quizform"):
            chosen = {}
            for i, qq in enumerate(st.session_state.quiz, 1):
                chosen[qq["id"]] = st.radio(
                    f"Câu {i}. {qq['question']}", list(qq["options"].keys()),
                    format_func=lambda k, o=qq["options"]: f"{k}. {o[k]}", index=None, key=f"r_{qq['id']}")
            submitted = st.form_submit_button("Nộp bài")
        if submitted:
            score = sum(1 for qq in st.session_state.quiz if chosen[qq["id"]] == qq["answer"])
            st.session_state.quiz_result = {"score": score, "chosen": chosen}
            st.session_state.quiz_history.insert(0, f"{datetime.now():%d/%m/%Y %H:%M}: {score}/{len(st.session_state.quiz)}")
        res = st.session_state.get("quiz_result")
        if res:
            st.success(f"Điểm: {res['score']}/{len(st.session_state.quiz)}")
            for i, qq in enumerate(st.session_state.quiz, 1):
                ok = res["chosen"][qq["id"]] == qq["answer"]
                (st.success if ok else st.error)(
                    f"Câu {i}: {'Đúng' if ok else 'Sai'} – đáp án {qq['answer']}. {qq['explain']}")
    if st.session_state.quiz_history:
        st.caption("Lịch sử: " + " | ".join(st.session_state.quiz_history[:10]))

# ---------------- Tab 4: Quản trị ----------------
with tab_admin:
    pw = st.text_input("Mật khẩu quản trị", type="password")
    if not pw:
        st.info("Nhập mật khẩu để vào trang quản trị.")
    elif pw != ADMIN_PASSWORD:
        st.error("⛔ Bạn không có quyền truy cập trang quản trị.")
    else:
        st.success("Đã đăng nhập quản trị.")
        vs = init_system()
        data = vs.get(include=["metadatas"])
        counts = {}
        for m in data["metadatas"]:
            key = (m["so_hieu"], m["file"], m["tinh_trang"])
            counts[key] = counts.get(key, 0) + 1
        st.subheader("Văn bản trong kho RAG")
        st.dataframe([{"Số hiệu": k[0], "File": k[1], "Tình trạng": k[2], "Số đoạn": v} for k, v in sorted(counts.items())],
                     width="stretch")

        st.subheader("Thêm / cập nhật văn bản")
        with st.form("upload"):
            up = st.file_uploader("File PDF hoặc TXT", type=["pdf", "txt"])
            so_hieu = st.text_input("Số hiệu (vd: 168/2024/NĐ-CP)")
            ten = st.text_input("Tên văn bản")
            tt = st.selectbox("Tình trạng", ["con_hieu_luc", "het_hieu_luc"])
            goc = st.text_input("Sửa đổi văn bản gốc số hiệu (nếu là văn bản sửa đổi)")
            ok = st.form_submit_button("Tải lên và nạp vào kho RAG")
        if ok:
            if not (up and so_hieu and ten):
                st.error("Cần chọn file, số hiệu và tên văn bản.")
            else:
                from app.ingest import ingest_pdf
                RAW.mkdir(parents=True, exist_ok=True)
                dest = RAW / up.name
                dest.write_bytes(up.getvalue())
                try:
                    n = ingest_pdf(dest, {"so_hieu": so_hieu, "ten": ten, "tinh_trang": tt, "sua_doi_goc": goc})
                    st.success(f"Đã nạp {n} đoạn từ {so_hieu}.")
                    log = RAW.parent / "update_log.jsonl"
                    with log.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"time": datetime.now().isoformat(), "so_hieu": so_hieu, "file": up.name, "chunks": n}, ensure_ascii=False) + "\n")
                except Exception as e:
                    st.error(str(e))

        st.subheader("Đổi tình trạng hiệu lực")
        with st.form("status"):
            files = sorted({k[1] for k in counts})
            fsel = st.selectbox("File", files)
            newtt = st.selectbox("Tình trạng mới", ["con_hieu_luc", "het_hieu_luc"])
            go = st.form_submit_button("Cập nhật")
        if go:
            ids = vs.get(where={"file": fsel})["ids"]
            vs._collection.update(ids=ids, metadatas=[{**m, "tinh_trang": newtt} for m in vs.get(where={"file": fsel})["metadatas"]])
            st.success(f"Đã đổi {fsel} thành {newtt}. Tải lại trang để xem.")

        log = RAW.parent / "update_log.jsonl"
        if log.exists():
            st.subheader("Lịch sử cập nhật")
            st.code(log.read_text(encoding="utf-8")[-2000:])
        st.caption("Lưu ý: trên Streamlit Cloud, dữ liệu tải lên bị mất khi ứng dụng khởi động lại. Văn bản cần giữ lâu dài hãy commit vào data/raw và data/catalog.json.")
