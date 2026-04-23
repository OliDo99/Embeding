import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────

CSV_PATH        = '../Anonymus/nick_anon_1000.csv'
CSV_SEP         = ',' 
ANSWER_COL      = 'anonymized_Answer'
INSTITUTION_COL = 'Institution'

DB_PATH         = './survey_vector_db'
COLLECTION      = 'survey_responses'

EMBEDDING_MODEL = 'BAAI/bge-m3'
MIN_ANSWER_LEN  = 10
BATCH_SIZE      = 64

# ── Load & deduplicate ────────────────────────────────────────────────────────

print("Loading CSV...")
df = pd.read_csv(CSV_PATH, sep=CSV_SEP)
df = df[df[ANSWER_COL].notna()]
df = df[df[ANSWER_COL].str.len() >= MIN_ANSWER_LEN]

total_before = len(df)

# Keep one row per unique (Answer, Institution) pair.
# If the same answer appears 5x from institution 1, store it once with count=5.
# This means: duplicates within one institution are collapsed.
# The same answer appearing in institution 1 AND institution 2 stays as two rows
# because that's a different data point (different student population said it).
df = (
    df.groupby([ANSWER_COL, INSTITUTION_COL], as_index=False)
      .size()
      .rename(columns={'size': 'count'})
      .reset_index(drop=True)
)

print(f"  {total_before} rows → {len(df)} unique (answer, institution) pairs")
print(f"  Removed {total_before - len(df)} duplicates")

# ── Embed ─────────────────────────────────────────────────────────────────────

print(f"\nEmbedding with '{EMBEDDING_MODEL}'...")
model = SentenceTransformer(EMBEDDING_MODEL)

embeddings = model.encode(
    df[ANSWER_COL].tolist(),
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
)

# ── Store in ChromaDB ─────────────────────────────────────────────────────────

print(f"\nWriting to ChromaDB at '{DB_PATH}'...")
client = chromadb.PersistentClient(path=DB_PATH)

try:
    client.delete_collection(COLLECTION)
    print("  Cleared existing collection")
except:
    pass

collection = client.create_collection(
    name=COLLECTION,
    metadata={"hnsw:space": "cosine"},
)

for start in tqdm(range(0, len(df), BATCH_SIZE), desc="  Inserting"):
    end   = min(start + BATCH_SIZE, len(df))
    batch = df.iloc[start:end]

    collection.add(
        ids        = [f"id_{i}" for i in batch.index],
        embeddings = embeddings[start:end].tolist(),
        documents  = batch[ANSWER_COL].tolist(),
        metadatas  = [
            {
                "institution": str(row[INSTITUTION_COL]),
                "count":       int(row["count"]),  # how many students said this
            }
            for _, row in batch.iterrows()
        ],
    )

print(f"\nDone — {collection.count()} unique items in database")
print("Run query.py to search")