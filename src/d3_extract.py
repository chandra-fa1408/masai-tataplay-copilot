# Part D task 3: validated structured extraction with retry and graceful failure

import os
import sys
import json
from typing import Literal, Optional
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mock_llm
import llm_client
from llm_client import call_llm, to_api_messages, retry_parse


class TicketRecord(BaseModel):
    """The record we want out of every ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# ---------- what Pydantic does with three hand-made inputs ----------
print("--- Pydantic on three hand-made inputs ---")
good = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=False)
print('urgency "3" becomes:', repr(good.urgency), "(type", type(good.urgency).__name__ + ")")

for label, bad in [("urgency=9", dict(category="billing", urgency=9, wants_refund=False)),
                   ('category="refund"', dict(category="refund", urgency=2, wants_refund=False))]:
    try:
        TicketRecord(**bad)
    except ValidationError as e:
        for err in e.errors():
            print(label, "-> field:", err["loc"][0], "| error type:", err["type"])

# ---------- the chain ----------
parser = PydanticOutputParser(pydantic_object=TicketRecord)

prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. Extract the ticket details as JSON. "
               "Use only the allowed categories. Respond with the JSON only.\n{format_instructions}"),
    ("human", "{ticket}"),
])
prompt = prompt.partial(format_instructions=parser.get_format_instructions())

last = {"messages": None, "reply": None}


def extract_fn(prompt_value):
    """Plain function in the chain: call the model and remember the messages and the reply."""
    messages = to_api_messages(prompt_value.to_messages())
    reply = call_llm(messages)
    last["messages"] = messages
    last["reply"] = reply
    return reply


chain = prompt | extract_fn | parser


def parse_reply(reply):
    """Parse one reply into a TicketRecord (raises if it is not valid)."""
    return parser.parse(reply)


def kind_of_failure(reply):
    """Say what kind of first-attempt failure this reply was."""
    try:
        data = json.loads(reply)
    except Exception:
        if "{" in reply:
            return "not JSON: chatty prose"
        return "not JSON: unreadable ticket"
    if isinstance(data, dict) and data.get("urgency") not in (1, 2, 3, 4, 5):
        return "valid JSON, urgency out of range"
    return "valid JSON, category outside the list"


# ---------- run all 150 tickets in file order ----------
tickets = pd.read_csv("data/raw/tickets.csv")
mock_llm.reset()
llm_client.reset_stats()

lines = []
failure_kinds = {}
valid_first = 0
valid_retry = 0
manual_review = 0
records = []

for i in range(len(tickets)):
    ticket_id = tickets["ticket_id"][i]
    text = tickets["text"][i]
    record = None
    attempts = 1
    try:
        record = chain.invoke({"ticket": text})
    except OutputParserException as e:
        kind = kind_of_failure(last["reply"])
        failure_kinds[kind] = failure_kinds.get(kind, 0) + 1
        record, attempts, error = retry_parse(last["messages"], last["reply"], e, parse_reply, max_retries=2)

    if record is not None:
        status = "valid"
        records.append(record)
        if attempts == 1:
            valid_first += 1
        else:
            valid_retry += 1
    else:
        status = "manual_review"
        manual_review += 1

    lines.append({
        "ticket_id": ticket_id,
        "status": status,
        "attempts": attempts,
        "record": json.loads(record.model_dump_json()) if record is not None else None,
    })

os.makedirs("outputs", exist_ok=True)
with open("outputs/ticket_extractions.jsonl", "w") as f:
    for line in lines:
        f.write(json.dumps(line) + "\n")

print("\n--- Outcome of the 150 tickets ---")
print("Valid on the first attempt:", valid_first)
print("Valid after one retry:", valid_retry)
print("manual_review:", manual_review)
print("First-attempt failures:", sum(failure_kinds.values()))
for kind, n in failure_kinds.items():
    print("  ", kind, ":", n)
print("Rate-limited responses recovered:", llm_client.stats["rate_limited"])
print("Among", len(records), "valid records: wants_refund true =",
      sum(1 for r in records if r.wants_refund),
      "| null subscriber_id =", sum(1 for r in records if r.subscriber_id is None))
print("Wrote outputs/ticket_extractions.jsonl with", len(lines), "lines")
