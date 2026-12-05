# Part D task 1: show how the client behaves

import os
import sys
import warnings

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mock_llm
import llm_client
from llm_client import call_llm, LLMError

# these demos send deliberately wrong requests, so never run them against a real endpoint
if os.environ.get("LLM_MODE") == "live":
    sys.exit("These demos only run against the mock. Unset LLM_MODE (it is set to live) and run again.")

good_headers = {"Authorization": "Bearer mock-key", "Content-Type": "application/json"}
simple = {"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "Hello"}],
          "temperature": 0.0, "max_tokens": 300}

# (a) missing Authorization header gives 401, wrong URL gives 404
print("--- (a) 401 and 404 ---")
mock_llm.reset()
r = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"}, json=simple)
print("No Authorization header:", r.status_code)
mock_llm.reset()
r = mock_llm.post("https://example.com/wrong", headers=good_headers, json=simple)
print("Wrong URL:", r.status_code)

# the same two mistakes through call_llm: a clear error and no retry
mock_llm.reset()
try:
    call_llm([{"role": "user", "content": "Hello"}], api_key="")
except LLMError as e:
    print("call_llm with an empty key ->", e, "| calls to post:", mock_llm._state["calls"])
mock_llm.reset()
try:
    call_llm([{"role": "user", "content": "Hello"}], url="https://example.com/wrong")
except LLMError as e:
    print("call_llm with a wrong URL  ->", e, "| calls to post:", mock_llm._state["calls"])

# (b) max_tokens = 3 gives finish_reason length
print("\n--- (b) finish_reason length ---")
mock_llm.reset()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    text = call_llm([{"role": "user", "content": "Hello"}], max_tokens=3)
print("Reply:", repr(text))
print("finish_reason:", llm_client.last_finish_reason)
print("Warning raised:", len(caught) == 1)

# (c) the model has no memory
print("\n--- (c) no memory ---")
mock_llm.reset()
alone = [{"role": "user", "content": "What is my name?"}]
print("Question alone:", call_llm(alone))
with_history = [
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Nice to meet you, Asha."},
    {"role": "user", "content": "What is my name?"},
]
print("With the earlier turn:", call_llm(with_history))

# (d) 30 calls, 3 rate limits, 33 calls to post
print("\n--- (d) retry on 429 ---")
mock_llm.reset()
llm_client.reset_stats()
for i in range(30):
    call_llm([{"role": "user", "content": "Hello"}])
print("Rate-limited responses recovered:", llm_client.stats["rate_limited"])
print("Total calls to post:", mock_llm._state["calls"])
