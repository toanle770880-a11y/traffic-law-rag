# Trợ lý pháp luật giao thông đường bộ (RAG)

Hỏi đáp có dẫn nguồn, nhận diện biển báo/tình huống, trắc nghiệm, quản trị văn bản.
Công nghệ: Streamlit, LangChain, HuggingFace embedding, ChromaDB, Gemini API.

## Chạy local
```bash
python -m venv .venv && .venv\Scripts\activate   # Windows
pip install -r requirements.txt
copy .env.example .env                           # rồi điền GEMINI_API_KEY
streamlit run streamlit_app.py
```
Lần chạy đầu tự nạp văn bản trong `data/raw` vào ChromaDB (khoảng 1–3 phút).

## Dữ liệu
Danh mục văn bản: `data/catalog.json`. Thêm văn bản mới: đặt file vào `data/raw/` và thêm một mục vào catalog.

## Đánh giá
`python eval/run_eval.py 5` (Recall@5, MRR) trên `eval/questions.json`.

Thông tin chỉ mang tính tham khảo.
