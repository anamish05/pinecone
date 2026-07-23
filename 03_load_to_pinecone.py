import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

PARQUET_FILE = "data/arxiv_subset.parquet"
EMBEDDINGS_FILE = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
EMBEDDING_DIM = 768
BATCH_SIZE = 200   # Pinecone рекомендує батчі до 200 векторів

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Створюємо індекс (якщо не існує)

# Перевірка наявності індексу та його створення за потреби
existing_indexes = [index_info["name"] for index_info in pc.list_indexes()]

if INDEX_NAME not in existing_indexes:
    print(f"--> Індекс '{INDEX_NAME}' не знайдено. Створюємо новий...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=EMBEDDING_DIM,
        metric="cosine",  # Для нормалізованих specter2_base рекомендується cosine
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1",  # Стандартний безкоштовний регіон Serverless
        ),
    )
    print(f"--> Індекс '{INDEX_NAME}' успішно створено!")
else:
    print(f"--> Індекс '{INDEX_NAME}' вже існує.")

index = pc.Index(INDEX_NAME)

print(f"--> Очищення всіх старих векторів з індексу '{INDEX_NAME}'...")
try:
    index.delete(delete_all=True)
    print("--> Старі вектори успішно видалено!")
except Exception as e:
    # Handle empty index case gracefully
    print(f"--> Примітка: Індекс вже був порожнім або сталися зміни ({e}).")

# --- КРОК 2: Завантаження даних ---
print("--> Читання паркету та ембеддингів...")
df = pd.read_parquet(PARQUET_FILE)
embeddings = np.load(EMBEDDINGS_FILE)

assert len(df) == len(
    embeddings
), f"Невідповідність розмірів: {len(df)} записів та {len(embeddings)} ембеддингів!"


# --- КРОК 3 та 4: Формування об'єктів та завантаження батчами ---
print("--> Підготовка та upsert даних у Pinecone...")

total_records = len(df)

# Обробка та відправка батчами по 200 елементів із tqdm
for i in tqdm(range(0, total_records, BATCH_SIZE), desc="Upserting batches"):
    batch_df = df.iloc[i : i + BATCH_SIZE]
    batch_emb = embeddings[i : i + BATCH_SIZE]

    vectors_to_upsert = []

    for idx, (_, row) in enumerate(batch_df.iterrows()):
        global_idx = i + idx

        # Формування обрізаних метаданих згідно вимог
        title_str = str(row.get("title", "")) if pd.notna(row.get("title")) else ""
        abstract_str = (
            str(row.get("abstract", "")) if pd.notna(row.get("abstract")) else ""
        )
        authors_str = (
            str(row.get("authors", "")) if pd.notna(row.get("authors")) else ""
        )
        categories_str = (
            str(row.get("category", "")) if pd.notna(row.get("category")) else ""
        )
        categories_list = categories_str.split()

        # Безпечна обробка року
        year_val = row.get("year")
        year_int = int(year_val) if pd.notna(year_val) else 0

        metadata = {
            "arxiv_id": str(row.get("id", "")),
            "title": title_str,
            "abstract": abstract_str[:500],  # До 500 символів
            "authors": authors_str[:200],  # До 200 символів
            "year": year_int,
            "category": categories_list,
        }

        # Об'єкт у форматі Pinecone
        vectors_to_upsert.append(
            {
                "id": f"paper_{global_idx}",
                "values": batch_emb[idx].tolist(),
                "metadata": metadata,
            }
        )

    # Виклик upsert для поточного батчу
    index.upsert(vectors=vectors_to_upsert)

print("--> Всі батчі успішно завантажено!")


# --- КРОК 5: Верифікація кількості векторів ---
stats = index.describe_index_stats()
total_vectors = stats.get("total_vector_count", 0)

print("\n" + "=" * 45)
print("ПІДСУМОК ЗАВАНТАЖЕННЯ У PINECONE:")
print("=" * 45)
print(f"Індекс:                    {INDEX_NAME}")
print(f"Загальна кількість векторів: {total_vectors}")
print("=" * 45 + "\n")