import os
import re
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ---------------------------------------------------------------------------
# 0. Налаштування середовища та констант
# ---------------------------------------------------------------------------
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
MODEL_NAME = "allenai/specter2_base"
PARQUET_PATH = "data/arxiv_subset.parquet"

INDEX_FIXED = "arxiv-chunks-fixed"
INDEX_SEMANTIC = "arxiv-chunks-semantic"
EMBEDDING_DIM = 768
BATCH_SIZE = 100

if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY не знайдено в .env файлі!")


# ---------------------------------------------------------------------------
# 1. Стратегії чанкування (Chunking Strategies)
# ---------------------------------------------------------------------------
def fixed_size_chunking(text: str, chunk_size: int = 80, overlap: int = 15) -> list[str]:
    """
    Fixed-size chunking: Розбиває текст на слова із заздалегідь визначеним
    розміром вікна та перекриттям (overlap).
    """
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk_words = words[i : i + chunk_size]
        chunks.append(" ".join(chunk_words))
        # Якщо дійшли до кінця тексту — зупиняємось
        if i + chunk_size >= len(words):
            break
    return chunks


def semantic_chunking(text: str, max_words: int = 90) -> list[str]:
    """
    Semantic chunking: Розбиває текст на речення і групує їх,
    щоб не розривати контекст всередині речення, до досягнення max_words.
    """
    # Розбиваємо текст на речення за знаками завершення (. ! ?)
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current_chunk = []
    current_word_count = 0

    for sentence in sentences:
        sentence_words = len(sentence.split())

        # Якщо поточний чанк + нове речення перевищують ліміт і поточний чанк не порожній
        if current_word_count + sentence_words > max_words and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_word_count = sentence_words
        else:
            current_chunk.append(sentence)
            current_word_count += sentence_words

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# ---------------------------------------------------------------------------
# 2. Допоміжні функції для Pinecone
# ---------------------------------------------------------------------------
def get_or_create_index(pc: Pinecone, index_name: str):
    """Створює новий індекс Pinecone або очищає існуючий."""
    existing_indexes = [idx["name"] for idx in pc.list_indexes()]

    if index_name not in existing_indexes:
        print(f"--> Створюємо новий індекс: '{index_name}'...")
        pc.create_index(
            name=index_name,
            dimension=EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    else:
        print(f"--> Індекс '{index_name}' вже існує. Очищаємо старі вектори...")
        idx = pc.Index(index_name)
        try:
            idx.delete(delete_all=True)
        except Exception as e:
            print(f"    (Примітки щодо очищення: {e})")

    return pc.Index(index_name)


def encode_texts(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    """Генерує L2-нормовані ембеддинги для списку текстів."""
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    return embeddings / norms


def upload_chunks_in_batches(index, index_name:str, chunk_records: list[dict], batch_size: int = 100):
    """Завантажує вектори з метаданими в Pinecone батчами з tqdm."""
    total = len(chunk_records)
    for i in tqdm(range(0, total, batch_size), desc=f"Upserting to {index_name}"):
        batch = chunk_records[i : i + batch_size]
        index.upsert(vectors=batch)


# ---------------------------------------------------------------------------
# 3. Основний процес
# ---------------------------------------------------------------------------
def main():
    print("[1/6] Завантаження моделей та даних...")
    pc = Pinecone(api_key=PINECONE_API_KEY)
    model = SentenceTransformer(MODEL_NAME)

    df = pd.read_parquet(PARQUET_PATH)

    # 1. Вибираємо 30 статей з найдовшими анотаціями
    print("[2/6] Відбір 30 статей із найдовшими анотаціями...")
    df["abstract_len"] = df["abstract"].str.len()
    top30_df = df.sort_values(by="abstract_len", ascending=False).head(30).reset_index(drop=True)

    print(f"    Найдовша анотація: {top30_df['abstract_len'].iloc[0]} символів")
    print(f"    Найкоротша серед топ-30: {top30_df['abstract_len'].iloc[-1]} символів")

    # 2. Підготовка індексів Pinecone
    print("\n[3/6] Ініціалізація Pinecone індексів...")
    idx_fixed = get_or_create_index(pc, INDEX_FIXED)
    idx_semantic = get_or_create_index(pc, INDEX_SEMANTIC)

    # 3. Генерація чанків та ембеддингів
    print("\n[4/6] Генерація чанків та обчислення ембеддингів...")

    fixed_vector_records = []
    semantic_vector_records = []

    for _, row in top30_df.iterrows():
        arxiv_id = str(row.get("id", ""))
        title = str(row.get("title", ""))
        abstract = str(row.get("abstract", ""))
        year = int(row.get("year", 0)) if pd.notna(row.get("year")) else 0

        # Отримання категорій у вигляді списку
        raw_cat = row.get("category") if "category" in row else row.get("categories", "")
        categories_list = str(raw_cat).split() if pd.notna(raw_cat) else []

        # --- A. Fixed Chunking ---
        f_chunks = fixed_size_chunking(abstract, chunk_size=80, overlap=15)
        if f_chunks:
            f_embeddings = encode_texts(model, f_chunks)
            for chunk_i, (chunk_txt, emb) in enumerate(zip(f_chunks, f_embeddings)):
                fixed_vector_records.append({
                    "id": f"{arxiv_id}_fixed_{chunk_i}",
                    "values": emb.tolist(),
                    "metadata": {
                        "arxiv_id": arxiv_id,
                        "title": title[:300],
                        "chunk_text": chunk_txt,
                        "chunk_index": chunk_i,
                        "year": year,
                        "category": categories_list,
                    }
                })

        # --- B. Semantic Chunking ---
        s_chunks = semantic_chunking(abstract, max_words=90)
        if s_chunks:
            s_embeddings = encode_texts(model, s_chunks)
            for chunk_i, (chunk_txt, emb) in enumerate(zip(s_chunks, s_embeddings)):
                semantic_vector_records.append({
                    "id": f"{arxiv_id}_semantic_{chunk_i}",
                    "values": emb.tolist(),
                    "metadata": {
                        "arxiv_id": arxiv_id,
                        "title": title[:300],
                        "chunk_text": chunk_txt,
                        "chunk_index": chunk_i,
                        "year": year,
                        "category": categories_list,
                    }
                })

    print(f"    Створено fixed-чанків: {len(fixed_vector_records)}")
    print(f"    Створено semantic-чанків: {len(semantic_vector_records)}")

    # 4. Завантаження чанків у Pinecone
    print("\n[5/6] Завантаження чанків у Pinecone...")
    upload_chunks_in_batches(idx_fixed, INDEX_FIXED, fixed_vector_records, batch_size=BATCH_SIZE)
    upload_chunks_in_batches(idx_semantic, INDEX_SEMANTIC, semantic_vector_records, batch_size=BATCH_SIZE)

    # 5. Демонстрація пошуку по чанках
    print("\n[6/6] Порівняльний пошук за запитами...")

    test_queries = [
        "neural network architectures for image recognition and feature extraction",
        "reinforcement learning strategies for optimal decision making",
    ]

    for q in test_queries:
        print(f"\n==================================================")
        print(f" ЗАПИТ: '{q}'")
        print(f"==================================================")

        q_vec = encode_texts(model, [q])[0].tolist()

        # Пошук у Fixed
        res_fixed = idx_fixed.query(vector=q_vec, top_k=3, include_metadata=True)
        print("\n--- ТОП-3 (Fixed-size Chunking) ---")
        for rank, match in enumerate(res_fixed.matches, 1):
            meta = match.metadata
            print(f"{rank}. [Score: {match.score:.4f}] {meta.get('title')}")
            print(f"   [Chunk #{meta.get('chunk_index')}]: {meta.get('chunk_text')[:160]}...")

        # Пошук у Semantic
        res_semantic = idx_semantic.query(vector=q_vec, top_k=3, include_metadata=True)
        print("\n--- ТОП-3 (Semantic Chunking) ---")
        for rank, match in enumerate(res_semantic.matches, 1):
            meta = match.metadata
            print(f"{rank}. [Score: {match.score:.4f}] {meta.get('title')}")
            print(f"   [Chunk #{meta.get('chunk_index')}]: {meta.get('chunk_text')[:160]}...")


if __name__ == "__main__":
    main()