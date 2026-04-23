import ollama
import pandas as pd
import json
import time

# ── Config ────────────────────────────────────────────────────────────────────

OUTPUT_CSV   = 'synthetic_survey_1000.csv'
OLLAMA_MODEL = 'gemma4:e4b'
BATCH_SIZE   = 12    # responses per call — keep small to avoid truncation

QUESTION = "Would you like to give your institution any other feedback on the teachers on your course programme?"

THEMES = [
    {"name": "Slow grading by Smith",                  "n": 180, "tone": "negative and frustrated. Mention Smith by name in most responses."},
    {"name": "Insufficient contact hours",              "n": 140, "tone": "negative, disappointed about too few lectures or sessions."},
    {"name": "Course depth & quality (positive)",       "n": 100, "tone": "positive and impressed with academic depth and real-world relevance."},
    {"name": "Unclear assessment criteria",             "n": 100, "tone": "negative, confused about rubrics and grading expectations."},
    {"name": "Poor teacher communication",              "n": 100, "tone": "negative, frustrated by slow or unclear teacher responses."},
    {"name": "Teaching style & explanation quality",    "n": 100, "tone": "mixed — some praise clarity, others find it too abstract or fast."},
    {"name": "Workload & time management",              "n":  90, "tone": "negative, overwhelmed by assignment load and deadlines."},
    {"name": "Student support & teacher availability",  "n":  80, "tone": "negative, teachers hard to reach, office hours rarely available."},
    {"name": "Technology & online resources",           "n":  60, "tone": "negative, tools unreliable or materials uploaded late."},
    {"name": "Diversity & inclusivity",                 "n":  50, "tone": "constructive or negative, curriculum lacks diversity or inclusion."},
]

# ── Generator ─────────────────────────────────────────────────────────────────

def get_batch(theme: str, tone: str, n: int, institution: int) -> list[str]:
    prompt = f"""Generate exactly {n} unique realistic student survey responses.

Survey question: "{QUESTION}"
Theme: {theme}
Tone: {tone}
Institution: {institution}

Rules:
- One sentence each, 10-20 words
- Every response must be differently worded
- ~70% Dutch, ~30% English, mixed naturally across the list
- Sound like real students, not templates
- No numbers, bullets, or prefixes

Return ONLY a valid JSON array of strings, nothing else:
["First response here.", "Second response here."]"""

    response = ollama.generate(
        model=OLLAMA_MODEL,
        prompt=prompt,
        format='json',
        options={'temperature': 0.9, 'num_predict': 2048}
    )

    raw = response['response'].strip()

    # Gemma sometimes wraps the array in an object like {"responses": [...]}
    # Handle both cases
    parsed = json.loads(raw)
    if isinstance(parsed, dict):
        # Grab the first list value found
        for v in parsed.values():
            if isinstance(v, list):
                return [str(x).strip() for x in v if str(x).strip()]
        return []
    elif isinstance(parsed, list):
        return [str(x).strip() for x in parsed if str(x).strip()]
    return []

# ── Main ──────────────────────────────────────────────────────────────────────

all_rows = []
seen     = set()

print(f"Generating responses with '{OLLAMA_MODEL}'...\n")

for t, theme in enumerate(THEMES):
    name      = theme["name"]
    tone      = theme["tone"]
    target    = theme["n"]
    collected = []
    attempts  = 0

    print(f"[{t+1}/{len(THEMES)}] {name} — need {target}")

    while len(collected) < target and attempts < 15:
        remaining = target - len(collected)
        batch_n   = min(BATCH_SIZE, remaining + 3)
        inst      = (attempts % 2) + 1   # alternate between institution 1 and 2

        try:
            batch = get_batch(name, tone, batch_n, inst)
            added = 0
            for text in batch:
                if len(text) >= 10 and text not in seen and len(collected) < target:
                    seen.add(text)
                    collected.append({"Answer": text, "Institution": inst})
                    added += 1
            print(f"  batch {attempts+1}: +{added}  ({len(collected)}/{target})")

        except json.JSONDecodeError as e:
            print(f"  batch {attempts+1}: JSON parse error — {e}")
        except Exception as e:
            print(f"  batch {attempts+1}: error — {e}")

        attempts += 1

    if len(collected) < target:
        print(f"  warning: only got {len(collected)}/{target} after {attempts} attempts")

    all_rows.extend(collected[:target])
    print(f"  done\n")

# ── Save ──────────────────────────────────────────────────────────────────────

import random
random.shuffle(all_rows)

df = pd.DataFrame(all_rows)
df.insert(0, 'ID', range(1, len(df) + 1))
df.to_csv(OUTPUT_CSV, index=False, sep=';')

print(f"Saved {len(df)} responses → {OUTPUT_CSV}")
print(f"Unique answers: {df['Answer'].nunique()}")