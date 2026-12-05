# Part D task 2: prompt design and few-shot ticket classification

import os
import sys
import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mock_llm
import llm_client
from llm_client import call_llm, to_api_messages

LABELS = ["billing", "signal", "plan_change", "cancellation"]

tickets = pd.read_csv("data/raw/tickets.csv")
tickets = tickets[tickets["text"] != "..."]           # drop the four unreadable tickets
examples = pd.read_csv("data/raw/few_shot_examples.csv")
print("Readable tickets:", len(tickets))

# ---------- the three system prompts ----------
weak_prompt = "TICKET CLASSIFIER. Classify the ticket."

strong_prompt = (
    "TICKET CLASSIFIER. You are a support ticket classifier for a DTH television company. "
    "Your task is to classify each customer ticket into exactly one category. "
    "The only allowed labels are: billing, signal, plan_change, cancellation. "
    "Respond with only the label. "
    "Do not create new labels."
)

# few-shot: the strong prompt plus the 13 examples in the format the mock reads
example_text = ""
for i in range(len(examples)):
    example_text = example_text + "\nTicket: " + examples["text"][i] + "\nLabel: " + examples["label"][i]
few_shot_prompt = strong_prompt + "\n\nExamples:" + example_text


def ask_model(prompt_value):
    """Plain function in the chain: take the prompt value, call the model, return the text."""
    messages = to_api_messages(prompt_value.to_messages())
    return call_llm(messages)


def build_chain(system_text):
    """Build prompt | function | StrOutputParser for one system prompt."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_text),
        ("human", "{ticket}"),
    ])
    return prompt | ask_model | StrOutputParser()


# ---------- run each prompt over the 146 tickets ----------
results = {}
for name, system_text in [("weak", weak_prompt), ("zero_shot", strong_prompt), ("few_shot", few_shot_prompt)]:
    mock_llm.reset()
    llm_client.reset_stats()
    chain = build_chain(system_text)

    outputs = []
    for text in tickets["text"]:
        reply = chain.invoke({"ticket": text})
        outputs.append(reply.strip())

    valid = sum(1 for o in outputs if o in LABELS)
    correct = sum(1 for o, t in zip(outputs, tickets["true_category"]) if o == t)
    results[name] = outputs
    print("\n" + name)
    print("  valid labels:", valid, "of", len(outputs))
    print("  correct:", correct, "(", round(correct / len(outputs) * 100, 2), "%)")
    print("  rate limits recovered:", llm_client.stats["rate_limited"])

# ---------- save ----------
out = pd.DataFrame({
    "ticket_id": tickets["ticket_id"].values,
    "true_category": tickets["true_category"].values,
    "zero_shot": results["zero_shot"],
    "few_shot": results["few_shot"],
})
os.makedirs("outputs", exist_ok=True)
out.to_csv("outputs/ticket_classification.csv", index=False)
print("\nWrote outputs/ticket_classification.csv with", len(out), "rows")

# ---------- the tickets few-shot still gets wrong ----------
wrong = out[out["few_shot"] != out["true_category"]]
print("\nTickets few-shot gets wrong:", len(wrong))
for i in range(len(wrong)):
    row = wrong.iloc[i]
    text = tickets[tickets["ticket_id"] == row["ticket_id"]]["text"].iloc[0]
    print(row["ticket_id"], "| true:", row["true_category"], "| few-shot:", row["few_shot"])
    print("   ", text)
