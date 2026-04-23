import chromadb
from sentence_transformers import SentenceTransformer

# ── Config ────────────────────────────────────────────────────────────────────

DB_PATH         = './survey_vector_db'
COLLECTION      = 'survey_responses'
EMBEDDING_MODEL = 'BAAI/bge-m3'

# ── Connect ───────────────────────────────────────────────────────────────────

print("Connecting to database...")
client     = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_collection(COLLECTION)
total      = collection.count()
print(f"  {total} responses loaded")

print("Loading embedding model...")
model = SentenceTransformer(EMBEDDING_MODEL)
print("  Ready\n")

# ── Score all entries ─────────────────────────────────────────────────────────

def score_all(query: str):
    vector = model.encode(query, normalize_embeddings=True).tolist()

    results = collection.query(
        query_embeddings=[vector],
        n_results=total,          # fetch every single entry
        include=["distances"],
    )

    scores = sorted([1 - d for d in results["distances"][0]], reverse=True)

    print(f"Query: \"{query}\"")
    print(f"Total entries scored: {len(scores)}\n")

    # Distribution table
    thresholds = [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
    print(f"  {'Threshold':>10}  {'Count':>6}  {'%':>6}  Bar")
    print("  " + "-" * 50)
    for t in thresholds:
        count = sum(1 for s in scores if s >= t)
        pct   = count / len(scores) * 100
        bar   = "█" * int(pct / 2)
        print(f"  {t:>10.1f}  {count:>6}  {pct:>5.1f}%  {bar}")

    print(f"\n  min: {min(scores):.3f}  |  max: {max(scores):.3f}  |  avg: {sum(scores)/len(scores):.3f}")

    # Show top 5 and bottom 5 for sanity check
    print(f"\n  Top 5 results:")
    top = collection.query(query_embeddings=[vector], n_results=5, include=["documents", "distances"])
    for doc, dist in zip(top["documents"][0], top["distances"][0]):
        print(f"    {1-dist:.3f}  {doc[:80]}")

    print(f"\n  Bottom 5 results (worst matches):")
    for doc, score in zip(
        collection.query(query_embeddings=[vector], n_results=total, include=["documents","distances"])["documents"][0][-5:],
        scores[-5:]
    ):
        print(f"    {score:.3f}  {doc[:80]}")

# ── Interactive loop ──────────────────────────────────────────────────────────

print("=" * 60)
print("Threshold finder — scores every entry in the DB")
print("Type a query to see the full score distribution")
print("Type 'quit' to exit")
print("=" * 60 + "\n")

while True:
    try:
        query = input("Query > ").strip()
    except (EOFError, KeyboardInterrupt):
        break

    if not query:
        continue
    if query.lower() in ("quit", "exit"):
        break

    score_all(query)
    print()