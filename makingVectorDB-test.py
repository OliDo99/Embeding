import pandas as pd
import chromadb
import time
import os
import tracemalloc
from sentence_transformers import SentenceTransformer

# ── Config ────────────────────────────────────────────────────────────────────

CSV_PATH        = '../Anonymus/nick_anon_1000.csv'
CSV_SEP         = ','
PARQUET_PATH    = '../Anonymus/nick_anon_1000.parquet'

ANSWER_COL      = 'Answer'
INSTITUTION_COL = 'Institution'
MIN_ANSWER_LEN  = 10
BATCH_SIZE      = 64
EMBEDDING_MODEL = 'BAAI/bge-m3'

RUNS = 3   # full ingest is slow — 3 runs is enough for a reliable average

# ── Setup — load model once, reused across all runs ───────────────────────────

print(f"Loading embedding model '{EMBEDDING_MODEL}'...")
model = SentenceTransformer(EMBEDDING_MODEL)
print("  Ready\n")

# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(df: pd.DataFrame, label: str):
    """Deduplicate → embed → insert into in-memory ChromaDB → drop."""

    # Deduplicate
    df = df[df[ANSWER_COL].notna()]
    df = df[df[ANSWER_COL].str.len() >= MIN_ANSWER_LEN]
    df = (
        df.groupby([ANSWER_COL, INSTITUTION_COL], as_index=False)
          .size()
          .rename(columns={'size': 'count'})
          .reset_index(drop=True)
    )

    # Embed
    embeddings = model.encode(
        df[ANSWER_COL].tolist(),
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        normalize_embeddings=True,
    )

    # Insert into a fresh in-memory ChromaDB (never saved to disk)
    client     = chromadb.EphemeralClient()
    collection = client.create_collection(
        name='benchmark_tmp',
        metadata={'hnsw:space': 'cosine'},
    )

    for start in range(0, len(df), BATCH_SIZE):
        end   = min(start + BATCH_SIZE, len(df))
        batch = df.iloc[start:end]
        collection.add(
            ids        = [f"id_{i}" for i in batch.index],
            embeddings = embeddings[start:end].tolist(),
            documents  = batch[ANSWER_COL].tolist(),
            metadatas  = [
                {"institution": str(row[INSTITUTION_COL]), "count": int(row["count"])}
                for _, row in batch.iterrows()
            ],
        )

    n_items = collection.count()
    # Drop — EphemeralClient is in-memory only, just delete the collection
    client.delete_collection('benchmark_tmp')
    return n_items

# ── Benchmark ─────────────────────────────────────────────────────────────────

def benchmark(read_fn, label, runs):
    times, mems = [], []
    n_items = 0

    for i in range(runs):
        df = read_fn()   # read outside the timer so we isolate pipeline cost

        tracemalloc.start()
        t0      = time.perf_counter()
        n_items = run_pipeline(df, label)
        elapsed = (time.perf_counter() - t0) * 1000
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        times.append(elapsed)
        mems.append(peak / 1024)
        print(f"  run {i+1}/{runs}: {elapsed:.0f} ms")

    return sum(times) / runs, sum(mems) / runs, n_items

print(f"Benchmarking full vector DB pipeline  ({RUNS} runs each)\n")
print("Note: file read time is excluded — this measures embed + insert only\n")

print("── CSV ──────────────────────────────────────────────────────")
csv_ms, csv_mem, csv_items = benchmark(
    lambda: pd.read_csv(CSV_PATH, sep=CSV_SEP),
    'CSV', RUNS
)

print("\n── Parquet ──────────────────────────────────────────────────")
pq_ms, pq_mem, pq_items = benchmark(
    lambda: pd.read_parquet(PARQUET_PATH),
    'Parquet', RUNS
)

# ── Report ────────────────────────────────────────────────────────────────────

csv_size_kb = os.path.getsize(CSV_PATH)     / 1024
pq_size_kb  = os.path.getsize(PARQUET_PATH) / 1024

def w(a, b):
    return 'parquet' if b < a else 'csv'

print(f"\n{'Metric':<30} {'CSV':>12} {'Parquet':>12} {'Winner':>10}")
print("-" * 68)
print(f"{'File size (KB)':<30} {csv_size_kb:>11.1f} {pq_size_kb:>11.1f}   {w(csv_size_kb, pq_size_kb):>8}")
print(f"{'Avg pipeline time (ms)':<30} {csv_ms:>11.1f} {pq_ms:>11.1f}   {w(csv_ms, pq_ms):>8}")
print(f"{'Peak memory (KB)':<30} {csv_mem:>11.1f} {pq_mem:>11.1f}   {w(csv_mem, pq_mem):>8}")
print(f"{'Items in DB':<30} {csv_items:>12,} {pq_items:>12,}")
print("-" * 68)
print(f"\nParquet pipeline is {csv_ms / pq_ms:.2f}x faster")
print(f"Parquet is {csv_size_kb / pq_size_kb:.1f}x smaller on disk")
print("\nNote: pipeline time covers deduplication + embedding + ChromaDB insert.")
print("Embedding dominates (~95% of time) so expect similar results for both.")