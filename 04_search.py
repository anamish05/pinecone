# scripts/04_search.py
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5
EMBEDDINGS_PATH = "embeddings/embeddings.npy"
METADATA_PATH = "data/arxiv_subset.parquet"

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")  # для отримання повного abstract

# 2. Функція кодування запиту в вектор
# ---------------------------------------------------------------------------
def encode_query(query_text: str) -> list[float]:
    """Генерує L2-нормований вектор для текстового запиту.

    Модель SPECTER2 очікує формат: Title + [SEP] + Abstract.
    Для запиту передаємо його як сукупність контексту та нормуємо для Cosine/DotProduct.
    """
    embedding = model.encode(query_text, convert_to_numpy=True)
    # L2-нормування (обов'язкове для косинусної схожості)
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    return embedding.tolist()

def print_pinecone_results(title_section: str, matches: list):
    """Допоміжна функція для гарного виводу результатів Pinecone."""
    print(f"\n==================================================")
    print(f" {title_section}")
    print(f"==================================================")
    for i, item in enumerate(matches, 1):
        meta = item.metadata
        score = item.score
        print(f"\n{i}. [Score: {score:.4f}] {meta.get('title', 'N/A')}")
        print(
            f"   Категорія: {meta.get('category', 'N/A')} | Рік: {meta.get('year', 'N/A')}"
        )
        abstract = meta.get("abstract", "N/A")
        short_abstract = (
            abstract[:150] + "..." if len(abstract) > 150 else abstract
        )
        print(f"   Абстракт: {short_abstract}")

# 3. Чистий семантичний пошук (Top-5)
# ---------------------------------------------------------------------------
query_text = "teaching machines to recognize objects in pictures"
print(f"\n[2/5] Генеруємо ембеддинг для запиту: '{query_text}'")
query_vector = encode_query(query_text)

print("[3/5] Виконуємо чистий семантичний пошук у Pinecone...")
search_results = index.query(
    vector=query_vector, top_k=5, include_metadata=True
)

print_pinecone_results("ТОП-5 РЕЗУЛЬТАТІВ (Чистий семантичний пошук)", search_results.matches)

# ---------------------------------------------------------------------------

df = pd.read_parquet("data/arxiv_subset.parquet") 

print("Розподіл років у датасеті:")
print(df["year"].value_counts().sort_index(ascending=False).head(10))

print("\nКількість статей з cs.LG після 2021 року:")
# Перевіряємо наявність за умовами
modern_cs_lg = df[(df["year"] >= 2021) & (df["category"].str.contains("cs.LG", na=False))]
print(len(modern_cs_lg))

# --------------------------------------------------------------------------
results_year_only = index.query(
    vector=query_vector,
    top_k=5,
    filter={"year": {"$gte": 2021}},
    include_metadata=True,
)
print("Year only count:", len(results_year_only.matches))

# Test 2: Check category alone
results_cat_only = index.query(
    vector=query_vector,
    top_k=5,
    filter={"category": {"$in": ["cs.LG"]}},
    include_metadata=True,
)
print("CS.LG only count:", len(results_cat_only.matches))

# 4. Пошук з фільтрацією метаданих
# ---------------------------------------------------------------------------
print("\n[4/5] Виконуємо пошук з фільтрацією метаданих...")

# Приклад A: Reinforcement Learning, cs.LG, за останні 5 років (2021-2026)
filter_a = {"category": {"$in": ["cs.LG"]}, "year": {"$gte": 2021}}

results_a = index.query(
    vector=query_vector, top_k=5, filter=filter_a, include_metadata=True
)
print_pinecone_results(
    "ФІЛЬТР A: Категорія cs.LG (Machine Learning) & Рік >= 2021",
    results_a.matches,
)

# Приклад B: Старі статті (до 2015 року включно), будь-яка категорія
filter_b = {"year": {"$lte": 2015}}

results_b = index.query(
    vector=query_vector, top_k=5, filter=filter_b, include_metadata=True
)
print_pinecone_results(
    "ФІЛЬТР B: Старі статті (Рік <= 2015, Будь-яка категорія)",
    results_b.matches,
)

print("\n--- ПОЯСНЕННЯ ВІДМІННОСТЕЙ У ВИДАЧІ ---")
print("1. Чистий пошук знаходить найближчі вектори у всьому просторі без обмежень.")
print("2. Фільтр A фокусується лише на сучасних працях з ML (cs.LG), що корисніше для актуальних алгоритмів.")
print("3. Фільтр B відсікає всі нові моделі й повертає фундаментальні або ранні дослідження з комп'ютерного зору/нейромереж.")

# 5. Порівняння метрик схожості локально (Cosine, Dot Product, L2 Distance)
# ---------------------------------------------------------------------------
print("\n[5/5] Локальне порівняння метрик схожості...")

try:
    # Завантажуємо ембеддинги та метадані
    embeddings = np.load(EMBEDDINGS_PATH)
    metadata_df = pd.read_parquet(METADATA_PATH)

    query_arr = np.array(query_vector)

    # 1. Cosine Similarity: оскільки query_arr і embeddings вже L2-нормовані,
    # Cosine Similarity дорівнює Dot Product від нормованих векторів.
    # Якщо embeddings не нормовані, нормуємо їх:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    norm_embeddings = embeddings / norms

    cosine_sims = np.dot(norm_embeddings, query_arr)

    # 2. Dot Product (на сирих ембеддингах)
    dot_products = np.dot(embeddings, query_arr)

    # 3. L2 (Euclidean) Distance: sqrt(sum((a - b)^2))
    # Чим МЕНША відстань L2, тим БІЛЬШЕ схожі вектори!
    l2_distances = np.linalg.norm(embeddings - query_arr, axis=1)

    # Отримуємо Топ-5 індексів для кожної метрики
    top5_cosine_idx = np.argsort(cosine_sims)[::-1][:5]
    top5_dot_idx = np.argsort(dot_products)[::-1][:5]
    top5_l2_idx = np.argsort(l2_distances)[:5]  # Для L2 беремо найменші!

    def print_local_top5(metric_name: str, indices: list, values: np.ndarray):
        print(f"\n--- Локальний ТОП-5: {metric_name} ---")
        for rank, idx in enumerate(indices, 1):
            row = metadata_df.iloc[idx]
            val = values[idx]
            print(
                f"{rank}. [Значення: {val:.4f}] {row.get('title', 'N/A')} ({row.get('year', 'N/A')})"
            )

    print_local_top5("Cosine Similarity (більше = краще)", top5_cosine_idx, cosine_sims)
    print_local_top5("Dot Product (більше = краще)", top5_dot_idx, dot_products)
    print_local_top5("L2 Distance (менше = краще)", top5_l2_idx, l2_distances)


except FileNotFoundError as e:
    print(
        f" Помилка завантаження локальних файлів: {e}. Перевірте шляхи до {EMBEDDINGS_PATH} та {METADATA_PATH}."
    )