import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import umap
import hdbscan
import ollama
import json
import time

# ── Config ────────────────────────────────────────────────────────────────────

CSV_PATH    = '../Anonymus/nick1000.csv'
CSV_SEP     = ';'
ANSWER_COL  = 'Answer'

# The survey question these answers are responding to.
# This is injected into the prompt — be specific, it directly improves output quality.
SURVEY_QUESTION = "What do you think about the teachers on your course program?"

EMBEDDING_MODEL = 'BAAI/bge-m3'
OLLAMA_MODEL    = 'gemma4:e4b'

TOP_N_THEMES = 3   # how many themes to return at the end

# UMAP
UMAP_N_COMPONENTS = 15
UMAP_N_NEIGHBORS  = 15
UMAP_MIN_DIST     = 0.0

# HDBSCAN — increase MIN_CLUSTER_SIZE to get fewer, broader clusters
HDBSCAN_MIN_CLUSTER_SIZE = 15
HDBSCAN_MIN_SAMPLES      = 5

SAMPLES_PER_CLUSTER = 7   # more samples = better LLM labeling accuracy

# ── Load ──────────────────────────────────────────────────────────────────────

print("Loading data...")
df = pd.read_csv(CSV_PATH, sep=CSV_SEP)
answers = df[ANSWER_COL].dropna().tolist()
print(f"  {len(answers)} answers loaded")

# ── Embed ─────────────────────────────────────────────────────────────────────

print(f"\nEmbedding with '{EMBEDDING_MODEL}'...")
t0 = time.time()
embedder = SentenceTransformer(EMBEDDING_MODEL)
embeddings = embedder.encode(answers, show_progress_bar=True, batch_size=32)
print(f"  Done in {time.time()-t0:.1f}s")

# ── UMAP ──────────────────────────────────────────────────────────────────────

print(f"\nReducing dimensions ({embeddings.shape[1]}d → {UMAP_N_COMPONENTS}d)...")
reducer = umap.UMAP(
    n_components=UMAP_N_COMPONENTS,
    n_neighbors=UMAP_N_NEIGHBORS,
    min_dist=UMAP_MIN_DIST,
    metric='cosine',
    random_state=42,
)
reduced = reducer.fit_transform(embeddings)

# ── HDBSCAN ───────────────────────────────────────────────────────────────────

print("\nClustering...")
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
    min_samples=HDBSCAN_MIN_SAMPLES,
    metric='euclidean',
    cluster_selection_method='eom',
)
labels = clusterer.fit_predict(reduced)

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise    = (labels == -1).sum()
print(f"  Clusters: {n_clusters}  |  Noise: {n_noise} ({100*n_noise/len(labels):.1f}%)")

df_working = df[df[ANSWER_COL].notna()].copy()
df_working = df_working.reset_index(drop=True)
df_working['Cluster'] = labels

# Sort clusters by size descending so we label the biggest ones first
cluster_sizes = (
    df_working[df_working['Cluster'] != -1]
    .groupby('Cluster')
    .size()
    .sort_values(ascending=False)
)
cluster_ids = cluster_sizes.index.tolist()

# ── LLM labeling ─────────────────────────────────────────────────────────────

print(f"\nLabeling {n_clusters} clusters...")

cluster_themes = []

for cluster_id in cluster_ids:
    cluster_texts = df_working[df_working['Cluster'] == cluster_id][ANSWER_COL].tolist()
    sample_texts  = cluster_texts[:SAMPLES_PER_CLUSTER]
    text_block    = "\n".join(f"- {t}" for t in sample_texts)

    prompt = f"""You are analyzing student survey responses.

Survey question: "{SURVEY_QUESTION}"

Below are {len(sample_texts)} student responses that were grouped together because they express similar ideas.

Responses:
{text_block}

Your task:
1. Identify the ONE specific theme these responses share. Be concrete and direct.
   - Good examples: "Slow grade returns", "Unavailable office hours", "Unclear assignment criteria", "Inspiring teaching style"
   - Bad examples: "Teaching quality", "Communication", "Feedback" (too vague)
   - Use 2-4 words maximum.
   - Write in English even if the responses are in Dutch.

2. Classify the overall sentiment as exactly one of: Positive, Negative, Neutral, Mixed

Output ONLY valid JSON, no explanation, no markdown.
Example: {{"theme": "Slow grade returns", "sentiment": "Negative"}}"""

    response = ollama.generate(
        model=OLLAMA_MODEL,
        prompt=prompt,
        format='json',
        options={'temperature': 0.1}
    )

    try:
        data       = json.loads(response['response'])
        theme_name = data.get('theme', 'Unknown').strip()
        sentiment  = data.get('sentiment', 'Neutral').strip()
        # Normalise sentiment to allowed values
        if sentiment not in ('Positive', 'Negative', 'Neutral', 'Mixed'):
            sentiment = 'Neutral'
    except json.JSONDecodeError:
        theme_name = "Parsing Error"
        sentiment  = "Neutral"

    cluster_themes.append({
        "Theme":     theme_name,
        "Sentiment": sentiment,
        "Count":     len(cluster_texts),
    })
    print(f"  [{cluster_id:>3}] {theme_name} ({sentiment}) — {len(cluster_texts)} responses")

# ── Top N results ─────────────────────────────────────────────────────────────

results_df = (
    pd.DataFrame(cluster_themes)
    .groupby(['Theme', 'Sentiment'])['Count']
    .sum()
    .reset_index()
    .sort_values('Count', ascending=False)
)

top_df = results_df.head(TOP_N_THEMES).reset_index(drop=True)
top_df.index += 1  # rank from 1

print(f"\n── Top {TOP_N_THEMES} themes for: \"{SURVEY_QUESTION}\" ──────────────────────")
print(top_df.to_string())

# ── Export ────────────────────────────────────────────────────────────────────

top_df.to_csv('dashboard_data_export.csv', index_label='Rank')
print("\nExported → dashboard_data_export.csv")

# Full results (all clusters) for reference
results_df.to_csv('all_themes.csv', index=False)
print("Full results → all_themes.csv")