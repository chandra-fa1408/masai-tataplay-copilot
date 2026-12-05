# Part D task 5: the Retention Copilot
# For each subscriber in outputs/retention_priority.csv: read facts from SQLite,
# re-score with the saved Part B model, look up policy chunks, ask the model for a
# brief, validate it and write outputs/retention_briefs.jsonl

import json
import os
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser

import mock_llm
import llm_client
from llm_client import call_llm, retry_parse
import rag
from features import AS_OF, NUMERIC, CATEGORICAL, add_recharge_features

DB_PATH = "data/tataplay.db"
AS_OF_TEXT = AS_OF.strftime("%Y-%m-%d")       # 2026-03-31

SYSTEM_MESSAGE = (
    "RETENTION BRIEF. Write a retention brief for the subscriber described in the facts. "
    "Reply with one JSON object only, with the keys subscriber_id, risk_band, recommended_action and policy_source. "
    "Use only the policy context below."
)

# the full action the policy text gives for each situation, and the only file that holds it
EXPECTED_ACTIONS = {
    "setup_call": "Offer an auto-renew setup call and a 7 day grace extension.",
    "loyalty_discount": "Offer a loyalty discount of 15 percent on the next three recharges.",
    "free_addon": "Offer a free add-on pack for 2 months.",
    "no_offer": "No retention offer applies; keep monitoring the account.",
}
POLICY_FILE = "retention_offers_policy.txt"


class RetentionBrief(BaseModel):
    """The brief the model must return."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


parser = PydanticOutputParser(pydantic_object=RetentionBrief)


def risk_band_for(probability):
    """High if the probability is at least 0.40, Medium if at least 0.20, otherwise Low."""
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def expected_offer(risk_band, tenure_months, n_failed):
    """The offer the policy text gives, as a key of EXPECTED_ACTIONS."""
    if risk_band == "High" and n_failed >= 3:
        return "setup_call"
    if risk_band == "High" and tenure_months >= 12:
        return "loyalty_discount"
    if risk_band == "High":
        return "free_addon"
    return "no_offer"


def check_brief(brief, subscriber_id, risk_band, expected_action):
    """Raise ValueError if the brief does not match what we sent or what the policy says.

    The subscriber_id and risk_band must be the ones we sent, the policy_source must be
    the retention offers policy, and the recommended_action must be exactly the action
    the policy gives for this subscriber.
    """
    if brief.subscriber_id != subscriber_id:
        raise ValueError("subscriber_id " + brief.subscriber_id + " does not match " + subscriber_id)
    if brief.risk_band != risk_band:
        raise ValueError("risk_band " + brief.risk_band + " does not match " + risk_band)
    if brief.policy_source != POLICY_FILE:
        raise ValueError("policy_source must be " + POLICY_FILE + ", not " + brief.policy_source)
    if brief.recommended_action != expected_action:
        raise ValueError("recommended_action must be: " + expected_action)


def read_facts(conn, subscriber_id):
    """Read tenure and failed recharges with SQL, and build the full feature row.

    tenure_months and the failed-recharge count come straight from SQL. The feature row for
    re-scoring comes from the same add_recharge_features function that Part B uses.
    Returns (tenure_months, n_failed, feature_row).
    """
    tenure_row = conn.execute(
        "SELECT tenure_months FROM subscribers WHERE subscriber_id = ?", (subscriber_id,)).fetchone()
    tenure_months = int(tenure_row[0])

    failed_row = conn.execute(
        "SELECT SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) FROM recharges "
        "WHERE subscriber_id = ? AND recharge_date <= ?", (subscriber_id, AS_OF_TEXT)).fetchone()
    n_failed = failed_row[0]
    if n_failed is None:                       # SQL NULL sum means no rows: treat as 0
        n_failed = 0
    n_failed = int(n_failed)

    subscriber = pd.read_sql_query(
        "SELECT * FROM subscribers WHERE subscriber_id = ?", conn, params=(subscriber_id,))
    recharges = pd.read_sql_query(
        "SELECT * FROM recharges WHERE subscriber_id = ?", conn, params=(subscriber_id,))
    row = add_recharge_features(subscriber, recharges)
    row = row.replace({None: np.nan})          # None from SQLite must become NaN for the pipeline
    assert int(row["n_failed_6m"].iloc[0]) == n_failed, "SQL count and feature row disagree"
    return tenure_months, n_failed, row


def build_user_message(subscriber_id, risk_band, tenure_months, n_failed, segment, hits):
    """Write the FACTS and POLICY CONTEXT message exactly in the form the brief asks for."""
    text = "FACTS:\n"
    text = text + "subscriber_id: " + subscriber_id + "\n"
    text = text + "risk_band: " + risk_band + "\n"
    text = text + "tenure_months: " + str(int(tenure_months)) + "\n"
    text = text + "failed_recharges_6m: " + str(int(n_failed)) + "\n"
    text = text + "segment: " + segment + "\n"
    text = text + "\nPOLICY CONTEXT:\n"
    blocks = []
    for h in hits:
        blocks.append("[" + h["source"] + "]\n" + h["text"])
    return text + "\n\n".join(blocks)


def build_brief(subscriber_id):
    """Build and validate the retention brief for one subscriber. Returns a dict for the jsonl file."""
    conn = sqlite3.connect(DB_PATH)
    tenure_months, n_failed, row = read_facts(conn, subscriber_id)
    conn.close()

    # probability from the priority list (Part C), and a re-score with the saved model
    priority = pd.read_csv("outputs/retention_priority.csv").set_index("subscriber_id")
    probability = float(priority.loc[subscriber_id, "churn_probability"])
    model = joblib.load("outputs/churn_model.joblib")
    rescored = float(model.predict_proba(row[NUMERIC + CATEGORICAL])[:, 1][0])
    assert abs(rescored - probability) < 0.00005, "re-scored probability does not match the file"

    risk_band = risk_band_for(probability)
    segments = pd.read_csv("outputs/segments.csv").set_index("subscriber_id")
    segment = segments.loc[subscriber_id, "segment_name"]

    query = ("retention offer for a " + risk_band + " risk subscriber with " + str(tenure_months)
             + " months tenure and " + str(n_failed) + " failed recharges")
    hits = rag.retrieve(query, k=3)

    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": build_user_message(subscriber_id, risk_band, tenure_months, n_failed, segment, hits)},
    ]

    expected_key = expected_offer(risk_band, tenure_months, n_failed)
    expected_action = EXPECTED_ACTIONS[expected_key]

    def parse_and_check(reply):
        """Parse the reply into a RetentionBrief and run the consistency checks."""
        brief = parser.parse(reply)
        check_brief(brief, subscriber_id, risk_band, expected_action)
        return brief

    reply = call_llm(messages)
    attempts = 1
    try:
        brief = parse_and_check(reply)
    except Exception as e:
        brief, attempts, error = retry_parse(messages, reply, e, parse_and_check, max_retries=2)

    valid = brief is not None
    follows_rule = valid and brief.recommended_action == expected_action
    return {
        "facts": {
            "subscriber_id": subscriber_id,
            "churn_probability": probability,
            "risk_band": risk_band,
            "tenure_months": tenure_months,
            "failed_recharges_6m": n_failed,
            "segment": segment,
        },
        "retrieved_sources": [h["source"] for h in hits],
        "attempts": attempts,
        "valid": valid,
        "brief": json.loads(brief.model_dump_json()) if valid else None,
        "expected_offer": expected_key,
        "follows_rule": bool(follows_rule),
    }


if __name__ == "__main__":
    priority = pd.read_csv("outputs/retention_priority.csv")
    mock_llm.reset()
    llm_client.reset_stats()

    results = []
    for subscriber_id in priority["subscriber_id"]:
        results.append(build_brief(subscriber_id))

    with open("outputs/retention_briefs.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print("Per subscriber:")
    for r in results:
        facts = r["facts"]
        action = r["brief"]["recommended_action"] if r["valid"] else "INVALID"
        print(facts["subscriber_id"], "| p =", round(facts["churn_probability"], 4), "|", facts["risk_band"],
              "| tenure", facts["tenure_months"], "| failed", facts["failed_recharges_6m"],
              "|", facts["segment"], "|", action, "|", r["brief"]["policy_source"] if r["valid"] else "")

    print("\nValid briefs:", sum(1 for r in results if r["valid"]), "of", len(results))
    print("Follow the rule:", sum(1 for r in results if r["follows_rule"]), "of", len(results))
    print("Needed a retry:", sum(1 for r in results if r["attempts"] > 1))
    print("\nPer risk band:")
    bands = pd.Series([r["facts"]["risk_band"] for r in results]).value_counts()
    print(bands.to_string())
    print("\nPer distinct recommended action:")
    actions = pd.Series([r["brief"]["recommended_action"] for r in results if r["valid"]]).value_counts()
    print(actions.to_string())
    print("\nSources:", sorted(set(r["brief"]["policy_source"] for r in results if r["valid"])))
    print("Wrote outputs/retention_briefs.jsonl with", len(results), "lines")
