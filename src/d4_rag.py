# Part D task 4: retrieval-augmented policy assistant

import os
import re
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mock_llm
import llm_client
from llm_client import call_llm
import rag

FALLBACK = "I don't have enough information to answer that."

questions = pd.read_csv("data/raw/policy_eval.csv")
answerable = questions[questions["expected_file"].notna()].reset_index(drop=True)
unanswerable = questions[questions["expected_file"].isna()].reset_index(drop=True)


def squash(text):
    """Lower-case a text and collapse all line breaks and spaces, so a fact can be searched for."""
    return " ".join(text.lower().split())


# ---------- (a) chunking ----------
print("--- (a) Chunks (size 400, overlap 60) ---")
policies = rag.read_policies()
total = 0
for file_name, text in policies.items():
    n = len(rag.chunk_text(text))
    total = total + n
    print(" ", file_name, ":", n)
print("  total:", total)

# ---------- (b) and (c) retrieval evaluation ----------
print("\n--- (c) Retrieval on the 16 questions ---")
top3_hits = 0
top1_hits = 0
answerable_sims = []
for i in range(len(answerable)):
    hits = rag.retrieve(answerable["question"][i], k=3)
    files = [h["source"] for h in hits]
    if answerable["expected_file"][i] in files:
        top3_hits = top3_hits + 1
    if files[0] == answerable["expected_file"][i]:
        top1_hits = top1_hits + 1
    answerable_sims.append(hits[0]["similarity"])
print("Correct file in the top 3:", top3_hits, "of", len(answerable))
print("Top-1 file correct:", top1_hits, "of", len(answerable))
print("Answerable top-1 similarity: min", round(min(answerable_sims), 3),
      " max", round(max(answerable_sims), 3), " mean", round(sum(answerable_sims) / len(answerable_sims), 3))

unanswerable_sims = []
for i in range(len(unanswerable)):
    hits = rag.retrieve(unanswerable["question"][i], k=3)
    unanswerable_sims.append(hits[0]["similarity"])
    print("  unanswerable:", round(hits[0]["similarity"], 3), "|", unanswerable["question"][i])

# keyword baseline
print("\nKeyword baseline:")
stop = mock_llm.STOP
policy_words = {}
for file_name, text in policies.items():
    policy_words[file_name] = set(re.findall(r"[a-z]+", text.lower()))

baseline_correct = 0
for i in range(len(answerable)):
    question_words = set(re.findall(r"[a-z]+", answerable["question"][i].lower())) - stop
    best_file = None
    best_count = -1
    for file_name in sorted(policy_words):             # alphabetical, so ties go to the first
        shared = len(question_words & policy_words[file_name])
        if shared > best_count:
            best_count = shared
            best_file = file_name
    if best_file == answerable["expected_file"][i]:
        baseline_correct = baseline_correct + 1
print("Keyword baseline top-1 correct:", baseline_correct, "of", len(answerable))

# ---------- (d) threshold and grounding ----------
lowest_answerable = min(answerable_sims)
highest_unanswerable = max(unanswerable_sims)
THRESHOLD = (lowest_answerable + highest_unanswerable) / 2
print("\n--- (d) Threshold ---")
print("Lowest answerable top-1:", round(lowest_answerable, 3))
print("Highest unanswerable top-1:", round(highest_unanswerable, 3))
print("Window between the ranges:", round(lowest_answerable - highest_unanswerable, 3))
print("Threshold (midpoint):", round(THRESHOLD, 3))

GROUNDED_SYSTEM = ("POLICY ASSISTANT. Answer the question using only the context below. "
                   "If the context does not contain the answer, say you do not have enough information.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."


def build_context(hits):
    """Write the retrieved chunks as [file name] on one line, then the chunk text, blocks separated by a blank line."""
    blocks = []
    for h in hits:
        blocks.append("[" + h["source"] + "]\n" + h["text"])
    return "\n\n".join(blocks)


def answer(question, size=400, overlap=60, threshold=THRESHOLD):
    """Answer a policy question from the retrieved chunks. Returns (answer, sources).

    If the best similarity is below the threshold, the fixed fallback sentence is
    returned without calling the model.
    """
    hits = rag.retrieve(question, k=3, size=size, overlap=overlap)
    sources = [h["source"] for h in hits]
    if hits[0]["similarity"] < threshold:
        return FALLBACK, sources
    user_message = "CONTEXT:\n" + build_context(hits) + "\nQUESTION:\n" + question
    messages = [{"role": "system", "content": GROUNDED_SYSTEM},
                {"role": "user", "content": user_message}]
    return call_llm(messages), sources


def ungrounded_answer(question):
    """Ask the model with no context and no threshold."""
    messages = [{"role": "system", "content": UNGROUNDED_SYSTEM},
                {"role": "user", "content": question}]
    return call_llm(messages)


mock_llm.reset()
rows = []
facts_in_answers = 0
fallbacks = 0
for i in range(len(questions)):
    q = questions["question"][i]
    expected_file = questions["expected_file"][i]
    expected_fact = questions["expected_fact"][i]
    hits = rag.retrieve(q, k=3)
    grounded, sources = answer(q)
    ungrounded = ungrounded_answer(q)
    if pd.isna(expected_file):
        if grounded == FALLBACK:
            fallbacks = fallbacks + 1
        hit3 = ""
    else:
        hit3 = expected_file in sources
        if squash(expected_fact) in squash(grounded):
            facts_in_answers = facts_in_answers + 1
    rows.append({
        "question": q,
        "expected_file": "" if pd.isna(expected_file) else expected_file,
        "top1_source": hits[0]["source"],
        "top1_similarity": round(hits[0]["similarity"], 3),
        "hit_at_3": hit3,
        "grounded_answer": grounded.replace("\n", " "),
        "ungrounded_answer": ungrounded,
    })

os.makedirs("outputs", exist_ok=True)
pd.DataFrame(rows).to_csv("outputs/rag_eval.csv", index=False)
print("\nGrounded answers that contain the expected fact:", facts_in_answers, "of", len(answerable))
print("Unanswerable questions that got the fallback sentence:", fallbacks, "of", len(unanswerable))
print("Distinct ungrounded answers:", len(set(r["ungrounded_answer"] for r in rows)))
print("Wrote outputs/rag_eval.csv with", len(rows), "rows")

# ---------- (e) smaller chunks ----------
print("\n--- (e) Chunk size 200, overlap 30 ---")
_, per_file_small = rag.build_collection(200, 30)
print("Chunk count:", sum(per_file_small.values()))

fact_in_chunks = 0
fact_in_answer = 0
for i in range(len(answerable)):
    q = answerable["question"][i]
    fact = squash(answerable["expected_fact"][i])
    hits = rag.retrieve(q, k=3, size=200, overlap=30)
    if fact in squash(" ".join(h["text"] for h in hits)):
        fact_in_chunks = fact_in_chunks + 1
    reply, _ = answer(q, size=200, overlap=30)
    if fact in squash(reply):
        fact_in_answer = fact_in_answer + 1
print("Expected fact in the top-3 chunks:", fact_in_chunks, "of", len(answerable))
print("Grounded answers that contain the fact:", fact_in_answer, "of", len(answerable))
