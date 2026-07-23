import os
import re
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# 0. Налаштування та константи
# ---------------------------------------------------------------------------
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
PARQUET_PATH = "data/arxiv_subset.parquet"
RRF_K = 60  # Стандартне значення константи згладжування для RRF

if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY не знайдено в .env файлі!")


# ---------------------------------------------------------------------------
# 1. Допоміжні функції для токенізації та ембеддингів
# ---------------------------------------------------------------------------
def simple_tokenizer(text: str) -> list[str]:
    """Проста токенізація для BM25: нижній регістр та виділення слів."""
    if not text:
        return []
    return re.findall(r"\w+", text.lower())


def get_normalized_embedding(model: SentenceTransformer, text: str) -> list[float]:
    """Генерує L2-нормований вектор для запиту."""
    emb = model.encode([text], convert_to_numpy=True, show_progress_bar=False)[0]
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm
    return emb.tolist()


# ---------------------------------------------------------------------------
# 2. Логіка Reciprocal Rank Fusion (RRF)
# ---------------------------------------------------------------------------
def reciprocal_rank_fusion(
    bm25_results: list[dict], vector_results: list[dict], k: int = 60, top_n: int = 5
) -> list[dict]:
    """
    Об'єднує та переранжує списки BM25 та векторного пошуку за формулою:
    RRF_score(doc) = sum(1 / (k + rank))
    """
    rrf_scores = {}
    doc_metadata = {}

    # 1. Обробка списку BM25
    for rank, item in enumerate(bm25_results, start=1):
        doc_id = item["arxiv_id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (k + rank))
        if doc_id not in doc_metadata:
            doc_metadata[doc_id] = {
                "title": item["title"],
                "authors": item["authors"],
                "year": item["year"],
            }

    # 2. Обробка списку Vector Search
    for rank, item in enumerate(vector_results, start=1):
        doc_id = item["arxiv_id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (k + rank))
        if doc_id not in doc_metadata:
            doc_metadata[doc_id] = {
                "title": item["title"],
                "authors": item["authors"],
                "year": item["year"],
            }

    # 3. Сортування за підсумковим RRF скором
    sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    # 4. Формування підсумкового списку
    final_results = []
    for doc_id, score in sorted_docs[:top_n]:
        meta = doc_metadata[doc_id]
        final_results.append({
            "arxiv_id": doc_id,
            "title": meta["title"],
            "authors": meta["authors"],
            "year": meta["year"],
            "rrf_score": score,
        })

    return final_results


# ---------------------------------------------------------------------------
# 3. Функції пошуку
# ---------------------------------------------------------------------------
def search_bm25(query: str, bm25_index: BM25Okapi, df: pd.DataFrame, top_k: int = 20) -> list[dict]:
    """Пошук за допомогою BM25 по з'єднаному полю title + abstract + authors."""
    tokenized_query = simple_tokenizer(query)
    scores = bm25_index.get_scores(tokenized_query)

    # Отримуємо індекси top_k елементів
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] <= 0:
            continue
        row = df.iloc[idx]
        results.append({
            "arxiv_id": str(row.get("id", "")),
            "title": str(row.get("title", "")),
            "authors": str(row.get("authors", "")),
            "year": int(row.get("year", 0)) if pd.notna(row.get("year")) else 0,
            "score": float(scores[idx]),
        })
    return results


def search_vector(query: str, pinecone_index, model: SentenceTransformer, top_k: int = 20) -> list[dict]:
    """Векторний пошук у Pinecone."""
    q_emb = get_normalized_embedding(model, query)
    res = pinecone_index.query(vector=q_emb, top_k=top_k, include_metadata=True)

    results = []
    for match in res.matches:
        meta = match.metadata
        results.append({
            "arxiv_id": meta.get("arxiv_id", match.id),
            "title": meta.get("title", ""),
            "authors": meta.get("authors", ""),
            "year": meta.get("year", 0),
            "score": float(match.score),
        })
    return results


# ---------------------------------------------------------------------------
# 4. Основний процес та демонстрація
# ---------------------------------------------------------------------------
def main():
    print("[1/5] Завантаження датасету та моделей...")
    df = pd.read_parquet(PARQUET_PATH)
    pc = Pinecone(api_key=PINECONE_API_KEY)
    pinecone_index = pc.Index(INDEX_NAME)
    model = SentenceTransformer(MODEL_NAME)

    # 1. Побудова локального BM25-індексу
    print("[2/5] Побудова BM25 індексу (title + abstract + authors)...")
    df["search_text"] = (
        df["title"].fillna("") + " " + df["abstract"].fillna("") + " " + df["authors"].fillna("")
    )
    corpus_tokens = [simple_tokenizer(text) for text in df["search_text"]]
    bm25 = BM25Okapi(corpus_tokens)
    print("    BM25 індекс успішно створено!")

    # Тестові запити
    test_queries = [
        ("Точний термін", "BERT fine-tuning"),
        ("Ім'я автора", "Yann LeCun convolutional networks"),
        ("Перефразування", "making computers understand human emotions from text"),
    ]

    print("\n[3/5] Запуск порівняльного пошуку...")

    for category, query in test_queries:
        print("\n" + "=" * 80)
        print(f" КАТЕГОРІЯ: {category} | ЗАПИТ: '{query}'")
        print("=" * 80)

        # Пошук BM25 та Vector (збираємо top-20 для кращого перекриття в RRF)
        bm25_res = search_bm25(query, bm25, df, top_k=20)
        vector_res = search_vector(query, pinecone_index, model, top_k=20)
        hybrid_res = reciprocal_rank_fusion(bm25_res, vector_res, k=RRF_K, top_n=5)

        # --- А. ТОП-5 BM25 ---
        print("\n--- ТОП-5: BM25 ---")
        if not bm25_res:
            print("  [Не знайдено результатів]")
        for r_idx, item in enumerate(bm25_res[:5], start=1):
            print(f"{r_idx}. [Score: {item['score']:.4f}] {item['title'][:70]}")
            print(f"   Автори: {item['authors'][:60]} | ID: {item['arxiv_id']}")

        # --- Б. ТОП-5 VECTOR ---
        print("\n--- ТОП-5: Векторний пошук (Pinecone) ---")
        for r_idx, item in enumerate(vector_res[:5], start=1):
            print(f"{r_idx}. [Score: {item['score']:.4f}] {item['title'][:70]}")
            print(f"   Автори: {item['authors'][:60]} | ID: {item['arxiv_id']}")

        # --- В. ТОП-5 HYBRID ---
        print("\n--- ТОП-5: Гібридний пошук (RRF) ---")
        for r_idx, item in enumerate(hybrid_res, start=1):
            print(f"{r_idx}. [RRF Score: {item['rrf_score']:.5f}] {item['title'][:70]}")
            print(f"   Автори: {item['authors'][:60]} | ID: {item['arxiv_id']}")


if __name__ == "__main__":
    main()