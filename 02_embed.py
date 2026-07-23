import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# 1. Шляхи до файлів
INPUT_PARQUET = "data/arxiv_subset.parquet"
OUTPUT_DIR = "embeddings"
OUTPUT_NPY = os.path.join(OUTPUT_DIR, "embeddings.npy")

print("--> Завантаження датасету з parquet...")
# 1. Завантаження датасету
df = pd.read_parquet(INPUT_PARQUET)

# 2. Підготовка текстів у форматі: title + " [SEP] " + abstract
print("--> Формування вхідних текстів із токеном [SEP]...")
texts = (df["title"].fillna("") + " [SEP] " + df["abstract"].fillna("")).tolist()

# 3. Ініціалізація моделі
model_name = "allenai/specter2_base"
print(f"--> Завантаження моделі {model_name}...")
model = SentenceTransformer(model_name)

# 4. Генерація ембеддингів
print("--> Генерація ембеддингів...")
embeddings = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True,
)

# 5. Перевірка та вивід статистики в консоль
print("\n" + "=" * 40)
print("СТАТИСТИКА ОБРОБКИ:")
print("=" * 40)
print(f"Загальна кількість оброблених текстів: {len(embeddings)}")
print(f"Розмірність ембеддингів:             {embeddings.shape[1]}")

# Обчислення норми першого вектора (L2-норма)
first_vector_norm = np.linalg.norm(embeddings[0])
print(f"Норма першого ембеддингу:           {first_vector_norm:.4f}")
print("=" * 40 + "\n")

# 7. Створення директорії embeddings при необхідності
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Створено директорію: {OUTPUT_DIR}")

# 6. Збереження результатів у NumPy файл
np.save(OUTPUT_NPY, embeddings)
print(f"--> Ембеддинги успішно збережено у файл: {OUTPUT_NPY}")