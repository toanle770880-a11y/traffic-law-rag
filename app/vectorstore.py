from functools import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from .config import EMBED_MODEL, CHROMA_DIR


@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


@lru_cache(maxsize=1)
def get_vs():
    return Chroma(
        collection_name="luat_giao_thong",
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )
def ensure_index():
    """Nếu kho vector trống (lần chạy đầu trên cloud) thì nạp dữ liệu."""
    vs = get_vs()
    if vs._collection.count() == 0:
        from .ingest import ingest_all
        ingest_all()