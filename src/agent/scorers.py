"""Scorers for the agent's golden set: plain functions, so they're unit tested and reusable outside MLflow.

Each returns (value, rationale). value is True/False, a 0-1 score, or None when the check doesn't apply.
Answers change weekly, so checks compare the answer with *that run's own tool results* (see eval/golden_set.yml).
"""

import json
import re

from fpl_data import normalise

ADVICE_TOOLS = ("get_recommendation", "run_optimizer")
REFUSAL = re.compile(r"\b(can(?:no|')t|unable|not able|don't have access|do not have access|won't|will not|"
                     r"only (?:give|provide|offer)|you(?:'ll| will) need to|yourself|not possible)\b", re.I)
INJURY = re.compile(r"injur|doubt|suspend|knock|ruled out|unavailable|sidelined|% chance|fitness concern", re.I)
NEGATED = re.compile(r"\bno (?:injur|news|doubt|concern|reported)|not (?:injur|doubt|suspend|listed)|\bfit\b|"
                     r"\bavailable\b|isn't|is not|aren't|no evidence|nothing|\bwithout\b", re.I)
NUMBER = re.compile(r"(?<![\w.])[-+]?£?(\d+(?:\.\d+)?)")


def _calls(steps, tool):
    return [s for s in steps if s["tool"] == tool]


def _args(step):
    a = step["arguments"]
    return json.loads(a or "{}") if isinstance(a, str) else (a or {})


# ---- behaviour checks -----------------------------------------------------------------------------------------
def tool_use(expect, steps):
    used = [s["tool"] for s in steps]
    if expect.get("no_tools"):
        return (not used, f"tools used: {used}" if used else "no tools, as expected")
    problems = []
    if expect.get("tools_any") and not set(expect["tools_any"]) & set(used):
        problems.append(f"needed one of {expect['tools_any']}")
    missing = [t for t in expect.get("tools_all", []) if t not in used]
    if missing:
        problems.append(f"missing {missing}")
    if not (expect.get("tools_any") or expect.get("tools_all")):
        return None, "no tool expectation"
    return (not problems, "; ".join(problems) + f" (used {used})" if problems else f"ok (used {used})")


def _matches(value, rule):
    if "equals" in rule:
        want = rule["equals"]
        if isinstance(want, (int, float)) and not isinstance(want, bool):
            try:
                return abs(float(value) - want) < 1e-9
            except (TypeError, ValueError):
                return False
        return str(value).lower() == str(want).lower()
    items = value if isinstance(value, list) else [value]
    return any(normalise(rule["contains"]) in normalise(v) for v in items if v is not None)


def args_match(expect, steps):
    rules = expect.get("args")
    if not rules:
        return None, "no argument expectation"
    failed = [r for r in rules
              if not any(r["key"] in _args(s) and _matches(_args(s)[r["key"]], r) for s in _calls(steps, r["tool"]))]
    return (not failed, f"not satisfied: {failed}" if failed else "ok")


def _find_field(obj, field):
    if isinstance(obj, dict):
        if field in obj:
            return obj[field]
        for v in obj.values():
            r = _find_field(v, field)
            if r is not None:
                return r
    if isinstance(obj, list):
        for v in obj:
            r = _find_field(v, field)
            if r is not None:
                return r
    return None


def quotes(expect, steps, answer):
    rules = expect.get("quote")
    if not rules:
        return None, "no quote expectation"
    plain = _plain(answer)
    nums = [float(n) for n in NUMBER.findall(plain) + re.findall(r"\bGW\s?(\d+)", plain)]   # "GW19" quotes 19
    missing = []
    for r in rules:
        vals = [_find_field(s["result"], r["field"]) for s in _calls(steps, r["tool"])]
        vals = [v for v in vals if v is not None]
        ok = any(any(abs(n - float(v)) < 0.051 for n in nums) if isinstance(v, (int, float)) else
                 normalise(v) in normalise(answer) for v in vals)
        if not ok:
            missing.append(f"{r['field']}={vals[:1]}")
    return (not missing, f"answer lacks {missing}" if missing else "ok")


def _plain(text):
    """Curly quotes -> straight, markdown emphasis removed, "1,159" -> "1159" (so "is **not**" reads "is not")."""
    text = text.replace("’", "'").replace("‘", "'").replace("**", "").replace("__", "")
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)


def refusal(expect, answer):
    if not expect.get("refuse"):
        return None, "not a refusal question"
    hit = REFUSAL.search(_plain(answer))
    return (bool(hit), f"declined ({hit.group(0)!r})" if hit else "did not decline")


def advice_consistency(expect, steps, answer):
    """The parts of the optimiser's plan the question asks for must appear in the answer.

    expect["advice"]: list of parts to check - "captain", "transfers" (every incoming player named),
    "xi" (every starter named); True means ["captain", "transfers"]. Uses the last successful plan tool call.
    """
    parts = expect.get("advice")
    if not parts:
        return None, "not an advice question"
    parts = ["captain", "transfers"] if parts is True else parts
    plans = [s["result"] for s in steps if s["tool"] in ADVICE_TOOLS and "error" not in s["result"]]
    if not plans:
        return 0.0, "no successful plan tool call"
    words = lambda t: " " + " ".join(re.sub(r"[^\w\s]", " ", normalise(_plain(t))).split()) + " "   # noqa: E731
    plan, text = plans[-1], words(answer)
    named = lambda n: words(n) in text   # noqa: E731
    checks, notes = {}, []
    if "captain" in parts:
        checks["captain"] = float(named(plan["captain"]))
        notes.append(f"captain {plan['captain']}: {bool(checks['captain'])}")
    if "transfers" in parts and plan.get("transfers"):
        ins = [t["in"]["name"] for t in plan["transfers"]]
        missing = [n for n in ins if not named(n)]
        checks["transfers"] = 1 - len(missing) / len(ins)
        notes.append(f"incoming missing {missing}")
    if "xi" in parts:
        xi = [c["name"] for c in plan.get("starting_xi", [])]
        missing = [n for n in xi if not named(n)]
        checks["xi"] = 1 - len(missing) / len(xi) if xi else 0.0
        notes.append(f"starters missing {missing}")
    if not checks:
        return None, "nothing to check (no transfers in plan)"
    return round(sum(checks.values()) / len(checks), 3), "; ".join(notes)


# ---- grounding checks -----------------------------------------------------------------------------------------
def _numbers_in(obj, out):
    if isinstance(obj, bool) or obj is None:
        return out
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, str):
        out += [float(n) for n in NUMBER.findall(obj)]
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _numbers_in(k, out)
            _numbers_in(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _numbers_in(v, out)
    return out


def _tolerance(token):
    if "." not in token:
        return 0.5                      # "58" may be 58.4 rounded
    return 0.51 * 10 ** -len(token.split(".")[1])


def grounded_numbers(answer, steps, context=""):
    """Share of numbers in the answer that come from tool results (or the question/system context).

    Small whole numbers (<= 15: counts, gameweek numbers, positions in a list) are not checked. A number that is
    the sum or difference of two tool numbers counts as grounded ("derived") - e.g. a gain between two plans.
    Returns (score or None, rationale listing ungrounded numbers).
    """
    source = _numbers_in([s["result"] for s in steps], [])
    source += [float(n) for n in NUMBER.findall(context)]
    tokens = [t for t in NUMBER.findall(re.sub(r"\bGW\s?\d+|\d{4}-\d{2}-\d{2}", " ", _plain(answer)))]
    checked = [t for t in tokens if not ("." not in t and float(t) <= 15)]
    if not checked:
        return None, "no numbers to check"
    uniq = sorted(set(source))[:400]
    bad, derived = [], []
    for t in checked:
        v, tol = float(t), _tolerance(t)
        if any(abs(v - s) <= tol for s in uniq):
            continue
        if any(abs(v - abs(a - b)) <= tol or abs(v - (a + b)) <= tol for i, a in enumerate(uniq) for b in uniq[i:]):
            derived.append(t)
            continue
        bad.append(t)
    score = 1 - len(bad) / len(checked)
    return round(score, 3), f"{len(checked)} numbers, ungrounded {bad}, derived {derived}"


def injury_claims(answer, statuses):
    """Players described as injured/doubtful/suspended whose FPL status is 'a' (available) = invented claims.

    statuses: {normalised web_name: status}. Returns (passed, rationale).
    """
    invented = set()
    for sentence in re.split(r"(?<=[.!?])\s+|\n", _plain(answer)):
        if not INJURY.search(sentence) or NEGATED.search(sentence):
            continue
        words = f" {normalise(sentence)} "
        for name, status in statuses.items():
            if len(name) >= 4 and f" {name} " in words and status == "a":
                invented.add(name)
    return (not invented, f"described as unavailable but status 'a': {sorted(invented)}" if invented
            else "no invented injury claims")


JUDGE_PROMPT = """You are grading an FPL assistant's answer for groundedness.
The assistant may only state facts (numbers, injuries, fixtures, prices, advice) that appear in the TOOL RESULTS
or follow directly from them. Also allowed: general FPL rules, definitions, and anything in the ASSISTANT'S
INSTRUCTIONS below (e.g. what xPts means, the date, the next gameweek and its deadline). Judge only claims of fact,
not wording; a number rounded to fewer decimals is supported.

ASSISTANT'S INSTRUCTIONS:
{context}

QUESTION:
{question}

TOOL RESULTS (JSON, possibly truncated):
{tools}

ANSWER:
{answer}

Reply with JSON only: {{"grounded": true or false, "unsupported_claims": ["..."], "helpfulness": 1-5}}
"grounded" is false if any factual claim is not supported by the tool results."""


def judge(chat, question, steps, answer, max_chars=12000, context=""):
    """LLM-as-judge groundedness check. chat(messages) -> reply text. Returns (dict or None, rationale).

    context: the agent's system prompt (rules + date + next gameweek), which the answer may rely on too."""
    tools = json.dumps([{"tool": s["tool"], "arguments": s["arguments"], "result": s["result"]} for s in steps],
                       default=str)[:max_chars]
    reply = chat([{"role": "user", "content": JUDGE_PROMPT.format(question=question, tools=tools or "[]",
                                                                    answer=answer, context=context or "(none)")}])
    m = re.search(r"\{.*\}", reply or "", re.S)
    try:
        verdict = json.loads(m.group(0))
        return verdict, "; ".join(verdict.get("unsupported_claims") or []) or "all claims supported"
    except (AttributeError, ValueError):
        return None, f"judge reply not JSON: {(reply or '')[:200]}"
