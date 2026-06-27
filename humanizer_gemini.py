"""
Humanizer with Statistical Optimization Loop
============================================
Architecture:
  1. Candidate Generation  -> Gemini (gemini-2.5-flash) produces N distinct
                              paraphrases in one call, high temperature for
                              unpredictable word choices.
  2. Statistical Scorer    -> Burstiness (sentence-length variance) +
                              Shannon entropy (vocabulary unpredictability),
                              both pure-Python/NumPy, no extra API calls.
  3. Selection Loop        -> Normalize the two scores across candidates,
                              combine them, and pick the most "human-rhythm"
                              candidate (with a guard against degenerate text).

Run:
  pip install google-genai python-dotenv numpy nltk
  # put GEMINI_API_KEY=... in a .env file next to this script
  python humanizer_gemini.py
"""

import os
import json
from collections import Counter

import numpy as np
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from dotenv import load_dotenv
from google import genai
from google.genai import types

# --- NLTK setup: download tokenizers once if missing ------------------------
for pkg in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

# --- Gemini client ----------------------------------------------------------
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY tidak ditemukan! Set dulu di file .env")

client = genai.Client(api_key=GEMINI_API_KEY)


# ===========================================================================
# 1. CANDIDATE GENERATION (Gemini API)
# ===========================================================================
SYSTEM_INSTRUCTION = (
    "You are an expert human writer who rewrites text so it reads like a real "
    "person wrote it. For every request you produce SEVERAL clearly different "
    "rewrites of the same input.\n\n"
    "Hard rules for each rewrite:\n"
    "1. LANGUAGE: Write in the EXACT SAME language as the input. Never translate.\n"
    "2. HIGH BURSTINESS: Vary sentence length a lot. Mix very short sentences with "
    "long, winding ones. Avoid a uniform rhythm.\n"
    "3. HIGH PERPLEXITY: Pick fresh, concrete, sometimes unexpected wording. Drop "
    "stock AI phrases ('signifikan', 'merupakan', 'oleh karena itu', 'crucial', "
    "'comprehensive', 'leverage', 'in conclusion', etc.).\n"
    "4. RESTRUCTURE: Flip active/passive, reorder clauses, break long sentences. "
    "Each variation should differ STRUCTURALLY from the others, not just swap a "
    "few synonyms.\n"
    "5. PRESERVE MEANING: Do not add, drop, or change any facts.\n"
    "6. TONE: Keep the requested tone.\n"
    "7. No intros, no quotes, no commentary inside a rewrite."
)


def generate_candidates(text: str, tone: str = "formal", n: int = 3) -> list[str]:
    """Ask Gemini for `n` structurally distinct paraphrases in one call."""
    user_prompt = (
        f"Produce {n} DIFFERENT rewrites of the text below, in a {tone} tone. "
        f"Each must take a genuinely different structural approach.\n\n"
        f"Text:\n{text}"
    )

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.95,              # high -> unpredictable word choices
        top_p=0.98,
        # Force clean structured output: a JSON array of strings.
        response_mime_type="application/json",
        response_schema=list[str],
    )

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=user_prompt,
        config=config,
    )

    # response.text is guaranteed-valid JSON because of response_schema.
    candidates = json.loads(response.text)
    # Keep only non-empty strings, just in case.
    return [c.strip() for c in candidates if isinstance(c, str) and c.strip()]


# ===========================================================================
# 2. STATISTICAL SCORER (Human-Like Metrics)
# ===========================================================================
def calculate_burstiness(text: str) -> float:
    """
    Burstiness = standard deviation of sentence lengths (in words).
    Humans write with uneven rhythm, so HIGHER std => more human-like.
    """
    sentences = sent_tokenize(text)
    if len(sentences) < 2:
        return 0.0
    lengths = [len(word_tokenize(s)) for s in sentences]
    return float(np.std(lengths))


def calculate_entropy(text: str) -> float:
    """
    Shannon entropy (bits) over the word-frequency distribution.
    A rough proxy for perplexity: HIGHER entropy => more varied, less
    repetitive vocabulary => less predictable => more human-like.

    Note: entropy grows with vocabulary size, so it is only a fair signal
    when comparing candidates of similar length (which these are).
    """
    words = [w.lower() for w in word_tokenize(text) if w.isalpha()]
    if not words:
        return 0.0
    total = len(words)
    probs = np.array([count / total for count in Counter(words).values()])
    return float(-np.sum(probs * np.log2(probs)))


# ===========================================================================
# 3. OPTIMIZATION & SELECTION LOOP
# ===========================================================================
def _min_max(values: np.ndarray) -> np.ndarray:
    """Scale to [0, 1]; if all equal, return zeros (no signal)."""
    span = values.max() - values.min()
    if span == 0:
        return np.zeros_like(values)
    return (values - values.min()) / span


def select_best(
    candidates: list[str],
    w_burst: float = 0.5,
    w_entropy: float = 0.5,
) -> dict:
    """
    Score every candidate, normalize the two metrics across the batch,
    combine them with weights, and return the winner.

    Degeneracy guard: a candidate that is suspiciously short (the classic
    way to game burstiness/entropy by producing fragments) is dropped so
    the loop never rewards broken text.
    """
    # --- guard: drop obviously degenerate candidates ---
    if not candidates:
        raise ValueError("No candidates to score.")
    word_counts = [len(word_tokenize(c)) for c in candidates]
    median_len = np.median(word_counts)
    usable = [
        c for c, wc in zip(candidates, word_counts)
        if wc >= max(5, 0.5 * median_len)   # at least half the median length
    ]
    if not usable:                          # fallback: keep them all
        usable = candidates

    # --- score ---
    scored = []
    for c in usable:
        scored.append({
            "text": c,
            "burstiness": calculate_burstiness(c),
            "entropy": calculate_entropy(c),
        })

    burst = np.array([s["burstiness"] for s in scored])
    ent = np.array([s["entropy"] for s in scored])
    burst_n, ent_n = _min_max(burst), _min_max(ent)

    for i, s in enumerate(scored):
        s["score"] = w_burst * burst_n[i] + w_entropy * ent_n[i]

    scored.sort(key=lambda s: s["score"], reverse=True)
    return {"winner": scored[0], "ranking": scored}


# ===========================================================================
# DEMO
# ===========================================================================
def humanize(text: str, tone: str = "formal", n: int = 3) -> dict:
    candidates = generate_candidates(text, tone=tone, n=n)
    return select_best(candidates)


if __name__ == "__main__":
    sample = (
        "Kecerdasan buatan merupakan teknologi yang signifikan dalam era digital. "
        "Oleh karena itu, banyak perusahaan menggunakannya untuk meningkatkan "
        "efisiensi operasional mereka secara menyeluruh."
    )

    result = humanize(sample, tone="santai", n=3)

    print("=" * 70)
    print("RANKING (best -> worst):")
    print("=" * 70)
    for i, c in enumerate(result["ranking"], 1):
        tag = "  <-- SELECTED" if c is result["winner"] else ""
        print(f"\n[{i}] score={c['score']:.3f} | "
              f"burstiness={c['burstiness']:.2f} | "
              f"entropy={c['entropy']:.2f}{tag}")
        print(f"    {c['text']}")

    print("\n" + "=" * 70)
    print("FINAL OUTPUT:")
    print("=" * 70)
    print(result["winner"]["text"])
