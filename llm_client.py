# Part D task 1: a reliable client for the chat API
#
# By default every call goes to the offline mock (mock_llm.py), which needs no key.
# To use a real endpoint instead, set these environment variables (nothing is stored in code):
#   LLM_MODE=live          switch from the mock to requests.post
#   LLM_API_KEY=...        the key, read from the environment only
#   LLM_URL=...            optional, defaults to the OpenRouter chat-completions URL

import os
import time
import warnings
import requests
import mock_llm

BASE_DELAY = 0.05          # seconds, doubled before each retry
MAX_RETRIES = 3            # retries on a 429 (so up to 4 calls for one request)
MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"

# counters other scripts can read to report what happened
stats = {"rate_limited": 0, "length_cutoffs": 0}
last_finish_reason = None


class LLMError(Exception):
    """Raised when the API answers with an error we should not retry, or retries run out."""


def reset_stats():
    """Set the counters of rate limits and length cut-offs back to zero."""
    stats["rate_limited"] = 0
    stats["length_cutoffs"] = 0


def _error_message(response):
    """Pull the error text out of an error response, or fall back to the raw text."""
    try:
        return response.json()["error"]["message"]
    except Exception:
        return response.text


def call_llm(messages, temperature=0.0, max_tokens=300, url=None, api_key=None):
    """Send a chat request and return the reply text (only when the status is 200).

    messages is a list of {"role": ..., "content": ...} dicts. The call retries
    only on 429, at most 3 times, waiting BASE_DELAY * 2**n seconds before retry
    number n (n = 0, 1, 2). A 400, 401 or 404 raises LLMError straight away.
    When the reply stops because of max_tokens (finish_reason "length") a
    warning is raised and the counter in stats is increased.
    The optional url and api_key let a caller override the defaults.
    """
    global last_finish_reason

    live = os.environ.get("LLM_MODE") == "live"
    if live:
        post = requests.post
        url = url or os.environ.get("LLM_URL", LIVE_URL)
        key = os.environ.get("LLM_API_KEY", "") if api_key is None else api_key
        if key == "":
            raise LLMError("LLM_MODE=live needs the key in the LLM_API_KEY environment variable")
    else:
        post = mock_llm.post
        url = url or mock_llm.URL
        key = "mock-key" if api_key is None else api_key   # the mock accepts any non-empty text

    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for n in range(MAX_RETRIES + 1):
        response = post(url, headers=headers, json=payload, timeout=30)
        code = response.status_code

        if code == 200:
            choice = response.json()["choices"][0]
            last_finish_reason = choice["finish_reason"]
            if last_finish_reason == "length":
                stats["length_cutoffs"] += 1
                warnings.warn("The reply was cut off because max_tokens was reached (finish_reason = length)")
            return choice["message"]["content"]

        if code == 429:
            if n < MAX_RETRIES:
                stats["rate_limited"] += 1
                time.sleep(BASE_DELAY * 2 ** n)
                continue
            raise LLMError("Rate limit (429) still there after " + str(MAX_RETRIES) + " retries")

        if code in (400, 401, 404):
            raise LLMError("Request failed with status " + str(code) + ": " + _error_message(response))

        raise LLMError("Unexpected status " + str(code) + ": " + _error_message(response))


ROLE_FOR_TYPE = {"system": "system", "human": "user", "ai": "assistant"}


def to_api_messages(langchain_messages):
    """Turn LangChain messages (type system / human / ai) into the API's role / content dicts."""
    api_messages = []
    for message in langchain_messages:
        api_messages.append({"role": ROLE_FOR_TYPE[message.type], "content": message.content})
    return api_messages


def retry_parse(messages, bad_reply, error, parse, max_retries=2):
    """Ask the model to correct a reply that failed validation, up to max_retries times.

    messages is the conversation so far, bad_reply the reply that failed and error
    the exception it raised. Each retry adds the bad reply as an assistant message
    and a user message starting with VALIDATION ERROR: followed by the error text.
    parse is a function that takes a reply and returns the validated record (or raises).
    Returns (record, attempts, last_error); record is None if every retry failed.
    """
    messages = list(messages)
    attempts = 1
    for retry in range(max_retries):
        messages.append({"role": "assistant", "content": bad_reply})
        messages.append({"role": "user", "content": "VALIDATION ERROR: " + str(error)})
        reply = call_llm(messages)
        attempts += 1
        try:
            return parse(reply), attempts, None
        except Exception as e:
            bad_reply = reply
            error = e
    return None, attempts, error
