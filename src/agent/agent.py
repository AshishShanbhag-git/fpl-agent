"""The FPL agent: an LLM that answers by calling tools (a "tool-calling loop").

How it works, per user question:
  1. Send the conversation + the tool descriptions to the LLM.
  2. If the LLM asks for tools, run them (FplTools) and send the results back. Repeat (at most MAX_STEPS times).
  3. When the LLM answers in plain text, that's the reply.
The LLM decides *which* data to fetch and explains it; the numbers come from the tools (xPts model, optimiser).

`llm(messages, tools) -> assistant message dict` is injected: `databricks_llm(endpoint)` calls a Databricks
Foundation Model endpoint; tests use a scripted fake.
"""

import contextlib
import json
import time
from datetime import datetime, timezone

from tools import TOOL_SPECS

# Chosen by the golden-set evaluation (2026-12-04, fpl-agent-eval): best tool use, arguments and refusals,
# fastest; gpt-oss-120b and llama-4-maverick missed what-if re-plans and out-of-scope refusals.
DEFAULT_ENDPOINT = "databricks-qwen35-122b-a10b"
MAX_STEPS = 8

SYSTEM_PROMPT = """You are an FPL (Fantasy Premier League) assistant for one manager, who does not watch matches.
Today is {today}. The next gameweek is GW{next_gw} (deadline {deadline} UTC).

Rules:
- Every number you state (xPts, prices, points, fixtures, chances of playing) must come from a tool result in this
  conversation. Never guess or use your own football knowledge for facts; it is out of date.
- Transfer, chip, captain and lineup advice must come from get_recommendation or run_optimizer. Do not invent
  your own picks. For what-ifs ("what if I keep X?"), call run_optimizer with constraints and compare horizon_score
  with the unconstrained plan.
- Only mention an injury, suspension or doubt if a tool reports it (status, news, chance_of_playing).
- xPts = expected FPL points from our model (an average outcome, so even top players are ~5-7 per gameweek).
  Differences under ~0.3 xPts are effectively a coin flip: say so instead of overstating them.
- Copy players, positions, teams, prices, fixtures and xPts exactly as tool results give them. Do not compute your
  own per-player gains or describe fixtures, opponents or form that no tool returned. If a detail is missing, say
  you don't have it or call another tool.
- Explain the "why" briefly with those numbers (xPts, fixtures, price, availability). Keep answers short: bullet
  points, no big tables unless asked.
- If a tool returns an error, explain it plainly or try a corrected call. If you lack the user's team id, ask for it.
- If the user says they have ALREADY made transfers or activated a chip this gameweek, call set_moves_already_made
  first (FPL hides them until the deadline), then answer. Mention that advice assumes those moves.
- When presenting a plan, include every transfer, starter and bench player it lists, exactly (don't drop any).
- No citation markers or raw JSON in the answer.
- Recommendations only: the manager makes transfers themselves in the FPL app."""


def _jsonable(o):
    if hasattr(o, "item"):          # numpy scalars
        return o.item()
    return str(o)


def text_of(message):
    """Assistant text from a chat message (some models return a list of content blocks incl. reasoning)."""
    c = message.get("content")
    if isinstance(c, list):
        return "".join(b.get("text", "") for b in c if b.get("type") == "text")
    return c or ""


class _NoSpan:
    def set_inputs(self, *_): pass
    def set_outputs(self, *_): pass
    def set_attributes(self, *_): pass


def _span(name, kind):
    """An MLflow trace span if MLflow is installed and tracing is on, else a do-nothing stand-in.

    A *trace* records one question end to end; each *span* inside it is one step (an LLM call or a tool call)
    with its inputs, outputs and timing. MLflow shows them as a timeline in the experiment's Traces tab.
    """
    try:
        import mlflow
        from mlflow.entities import SpanType
    except ImportError:
        return contextlib.nullcontext(_NoSpan())
    return mlflow.start_span(name=name, span_type=getattr(SpanType, kind))


class FplAgent:
    def __init__(self, llm, tools, max_steps=MAX_STEPS):
        self.llm, self.tools, self.max_steps = llm, tools, max_steps

    def system_message(self):
        d = self.tools.data
        return {"role": "system", "content": SYSTEM_PROMPT.format(
            today=datetime.now(timezone.utc).strftime("%Y-%m-%d"), next_gw=d.next_gw,
            deadline=str(d.next_deadline)[:16])}

    def _call_llm(self, messages, usage):
        with _span("llm", "CHAT_MODEL") as span:
            span.set_inputs({"messages": messages[-3:], "n_messages": len(messages)})
            msg = dict(self.llm(messages, TOOL_SPECS))
            u = msg.pop("_usage", None) or {}
            usage["llm_calls"] += 1
            usage["prompt_tokens"] += u.get("prompt_tokens", 0)
            usage["completion_tokens"] += u.get("completion_tokens", 0)
            span.set_outputs(msg)
            span.set_attributes({"prompt_tokens": u.get("prompt_tokens", 0),
                                 "completion_tokens": u.get("completion_tokens", 0)})
        return msg

    def run(self, history):
        """history: [{"role": "user"|"assistant", "content": str}, ...] ending with the user's question.

        Returns {"answer", "steps": [{"tool", "arguments", "result", "seconds"}], "usage": tokens + LLM calls,
        "seconds": total time, "messages": full transcript}.
        """
        started = time.perf_counter()
        usage = {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        with _span("fpl_agent", "AGENT") as root:
            root.set_inputs({"question": history[-1]["content"], "turns": len(history)})
            out = self._loop(history, usage)
            out.update(usage=usage, seconds=round(time.perf_counter() - started, 2))
            root.set_outputs({"answer": out["answer"], "tools": [s["tool"] for s in out["steps"]]})
            root.set_attributes(usage)
        return out

    def _loop(self, history, usage):
        messages = [self.system_message()] + list(history)
        steps = []
        for _ in range(self.max_steps):
            msg = self._call_llm(messages, usage)
            calls = msg.get("tool_calls") or []
            if not calls and not text_of(msg).strip():
                # some models occasionally stop after reasoning with no text: ask once more for the answer
                messages.append({"role": "user", "content": "Please write your answer now, using the tool results."})
                msg = self._call_llm(messages, usage)
                calls = msg.get("tool_calls") or []
            if not calls:
                return {"answer": text_of(msg), "steps": steps, "messages": messages + [msg]}
            messages.append({"role": "assistant", "content": text_of(msg) or None, "tool_calls": calls})
            for c in calls:
                name, args = c["function"]["name"], c["function"].get("arguments") or "{}"
                with _span(name, "TOOL") as span:
                    span.set_inputs({"arguments": args})
                    t = time.perf_counter()
                    result = self.tools.call(name, args)
                    span.set_outputs(result)
                steps.append({"tool": name, "arguments": args, "result": result,
                              "seconds": round(time.perf_counter() - t, 2)})
                messages.append({"role": "tool", "tool_call_id": c["id"],
                                 "content": json.dumps(result, default=_jsonable)})
        return {"answer": "Sorry, I couldn't finish that within the tool-call limit. Try a narrower question.",
                "steps": steps, "messages": messages}


def databricks_llm(endpoint=DEFAULT_ENDPOINT, client=None, max_tokens=1500, temperature=0.0):
    """llm() that calls a Databricks model serving endpoint (OpenAI-compatible chat format).

    The returned message carries the call's token counts under "_usage" (the agent removes it).
    """
    from databricks.sdk import WorkspaceClient
    w = client or WorkspaceClient()

    def llm(messages, tools):
        body = {"messages": messages, "tools": tools, "max_tokens": max_tokens, "temperature": temperature}
        r = w.api_client.do("POST", f"/serving-endpoints/{endpoint}/invocations", body=body)
        return {**r["choices"][0]["message"], "_usage": r.get("usage")}
    return llm
