"""LLM judge via the e-INFRA CZ API, and the RAGAS faithfulness metric.

RAGAS faithfulness (Es et al., 2023): an LLM (1) splits the answer into atomic
statements and (2) judges for each statement whether it can be directly inferred
from the context. The score is the share of supported statements. This file
reimplements those two steps with prompts following the RAGAS formulation, so the
judge model is the only external dependency.

The API key is read from the environment variable E_INFRA_API_TOKEN.
"""
import json
import os
import re
import time

import requests

BASE_URL = os.environ.get("LLM_BASE_URL", "https://llm.ai.e-infra.cz/v1")
DEFAULT_MODEL = "deepseek-v4.1-flash"

STATEMENTS_PROMPT = """Given a question and an answer, break the answer down into one or more fully understandable statements. Each statement must be self-contained (replace pronouns with the entities they refer to) and express a single claim. Do not add information that is not in the answer.

Question: {question}
Answer: {answer}

Return only JSON in the form {{"statements": ["...", "..."]}}."""

VERDICT_PROMPT = """Your task is to judge the faithfulness of a series of statements based on a given context. For each statement, return verdict 1 if the statement can be directly inferred from the context, or 0 if it cannot be directly inferred from the context. Give a short reason for each verdict.

Context:
{context}

Statements:
{statements}

Return only JSON in the form {{"verdicts": [{{"statement": "...", "reason": "...", "verdict": 0 or 1}}, ...]}}, with one entry per statement, in the same order."""


class JudgeError(RuntimeError):
    pass


def chat(prompt, model=DEFAULT_MODEL, max_tokens=8000, retries=6):
    """One chat completion at temperature 0, retrying on rate limits and server errors.

    Asks the server to skip the model's hidden reasoning ("thinking"), which otherwise
    can use up the token budget and leave the answer empty.
    """
    key = os.environ.get("E_INFRA_API_TOKEN")
    if not key:
        raise JudgeError("E_INFRA_API_TOKEN is not set (source ~/.einfra_token)")
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
    for attempt in range(retries):
        try:
            r = requests.post(f"{BASE_URL}/chat/completions", json=body, timeout=180,
                              headers={"Authorization": f"Bearer {key}"})
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            choice = r.json()["choices"][0]
            msg = choice.get("message") or {}
            text = msg.get("content") or ""
            if not text.strip():
                # some servers put the whole reply into the reasoning field
                text = msg.get("reasoning_content") or msg.get("reasoning") or ""
            if not text.strip():
                raise JudgeError(f"empty reply (finish_reason={choice.get('finish_reason')})")
            if choice.get("finish_reason") == "length":
                raise JudgeError("reply cut off at max_tokens")
            return text
        if r.status_code == 400 and "chat_template_kwargs" in body and "chat_template_kwargs" in r.text:
            body.pop("chat_template_kwargs")      # server does not accept the setting: retry without it
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(60, 2 ** attempt * 3))
            continue
        raise JudgeError(f"HTTP {r.status_code}: {r.text[:300]}")
    raise JudgeError("too many failed attempts")


def parse_json(text):
    """Extract the first JSON object from a model reply (tolerates code fences and preambles)."""
    text = re.sub(r"<think>[\s\S]*?</think>", "", text)
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        raise JudgeError(f"no JSON in reply: {text[:200]}")
    return json.loads(m.group(0))


def faithfulness(question, answer, context, model=DEFAULT_MODEL):
    """RAGAS faithfulness: returns {'score', 'statements', 'verdicts'}."""
    st = parse_json(chat(STATEMENTS_PROMPT.format(question=question, answer=answer), model))["statements"]
    st = [s for s in st if isinstance(s, str) and s.strip()]
    if not st:
        return {"score": None, "statements": [], "verdicts": []}
    listed = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(st))
    vs = parse_json(chat(VERDICT_PROMPT.format(context=context, statements=listed), model))["verdicts"]
    verdicts = [int(v.get("verdict", 0)) if isinstance(v, dict) else 0 for v in vs][: len(st)]
    if len(verdicts) < len(st):
        raise JudgeError("fewer verdicts than statements")
    reasons = [v.get("reason", "") if isinstance(v, dict) else "" for v in vs][: len(st)]
    return {"score": sum(verdicts) / len(st), "statements": st, "verdicts": verdicts, "reasons": reasons}


def context_from_parts(header, units):
    """Readable RAGAS context: target profiles plus labelled evidence units."""
    m = re.search(r"Business title:\s*([\s\S]*?)\.\s*Business profile:\s*([\s\S]*?)\s*User profile:\s*([\s\S]*)$", header)
    if m:
        title, biz, user = m.group(1), m.group(2), re.sub(r"\s*###\s*$", "", m.group(3))
        parts = [f"Target business: {title}. {biz}", f"Target user: {user}"]
    else:
        parts = [header.strip()]
    names = {"U": "Similar user", "I": "Related business", "P": "Path of visits"}
    for k, v in units.items():
        if v:
            parts.append(f"{names[k[0]]} {k[1]}: {v}")
    return "\n".join(parts), (m.group(1) if m else "the business")
