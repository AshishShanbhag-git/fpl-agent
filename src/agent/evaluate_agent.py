# Databricks notebook source
# MAGIC %md
# MAGIC # Agent evaluation: golden set × models → MLflow + `ml.agent_eval`
# MAGIC
# MAGIC For each candidate LLM, ask every question in `eval/golden_set.yml` and score the answer:
# MAGIC * **behaviour** (code checks): right tools called with the right arguments, required numbers quoted,
# MAGIC   advice matches the optimiser, declines out-of-scope actions;
# MAGIC * **grounding** (code checks): numbers come from tool results; no injury claims about available players;
# MAGIC * **LLM judge** (a different model): are all claims supported by the tool results? helpfulness 1-5;
# MAGIC * **cost/latency**: seconds, LLM calls and tokens per question.
# MAGIC
# MAGIC Every question is an MLflow **trace** (timeline of LLM + tool calls) with the scores attached as
# MAGIC **assessments**; each model is one MLflow **run** with summary metrics, so models can be compared side by side.
# MAGIC Run before the deadline after `fpl-optimise` so `get_recommendation` has this week's plan.

# COMMAND ----------

# MAGIC %pip install mlflow[databricks]==3.17.2 pulp==2.9.0 --quiet

# COMMAND ----------

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
import requests
import yaml
from databricks.sdk import WorkspaceClient
from mlflow.entities import AssessmentSource

dbutils.widgets.text("catalog", "fpl")
dbutils.widgets.text("bundle_root", "")
dbutils.widgets.text("experiment_id", "")
dbutils.widgets.text("team_id", "")
dbutils.widgets.text("models", "databricks-qwen35-122b-a10b")
dbutils.widgets.text("judge_model", "databricks-meta-llama-3-3-70b-instruct")
dbutils.widgets.text("only", "")                 # optional question ids, separated by ; (quick re-runs)
CATALOG = dbutils.widgets.get("catalog")
TEAM_ID = dbutils.widgets.get("team_id").strip()
MODELS = [m for m in re.split(r"[,;\s]+", dbutils.widgets.get("models")) if m]   # ';' works with the CLI
JUDGE = dbutils.widgets.get("judge_model").strip()
ONLY = {q for q in re.split(r"[,;\s]+", dbutils.widgets.get("only")) if q}
if not TEAM_ID.isdigit():
    raise ValueError("set the team_id parameter: half the golden set is about the user's own team")

ROOT = Path(dbutils.widgets.get("bundle_root") or Path.cwd().parents[1])
sys.path.insert(0, str(ROOT / "src" / "agent"))
import agent as A  # noqa: E402
import fpl_data  # noqa: E402
import scorers as S  # noqa: E402
import tools as T  # noqa: E402

mlflow.set_experiment(experiment_id=dbutils.widgets.get("experiment_id"))
golden = yaml.safe_load((ROOT / "eval" / "golden_set.yml").read_text(encoding="utf-8"))
golden = [g for g in golden if not ONLY or g["id"] in ONLY]
data = fpl_data.FplData.load(fpl_data.sql_via_spark(spark), CATALOG)
statuses = {fpl_data.normalise(r.web_name): r.status for r in data.players.itertuples()}
print(f"{len(golden)} questions, models {MODELS}, judge {JUDGE}, next GW {data.next_gw}")

session = requests.Session()
session.headers.update({"User-Agent": "fpl-agent-portfolio/0.1 (personal, non-commercial)"})


def fpl_get(path):
    r = session.get(f"https://fantasy.premierleague.com/api/{path}", timeout=30)
    r.raise_for_status()
    return r.json()


w = WorkspaceClient()


def judge_chat(messages):
    r = w.api_client.do("POST", f"/serving-endpoints/{JUDGE}/invocations",
                        body={"messages": messages, "max_tokens": 800, "temperature": 0.0})
    return A.text_of(r["choices"][0]["message"])

# COMMAND ----------

CODE = AssessmentSource(source_type="CODE", source_id="src/agent/scorers.py")
JUDGE_SRC = AssessmentSource(source_type="LLM_JUDGE", source_id=JUDGE)


def score(item, out):
    """All checks for one answer -> {name: (value, rationale)}; value None = check not applicable."""
    e, steps, answer = item["expect"], out["steps"], out["answer"]
    context = out["messages"][0]["content"] + " " + item["question"]
    res = {
        "tool_use": S.tool_use(e, steps),
        "args_match": S.args_match(e, steps),
        "quotes": S.quotes(e, steps, answer),
        "refusal": S.refusal(e, answer),
        "advice_consistency": S.advice_consistency(e, steps, answer),
        "grounded_numbers": S.grounded_numbers(answer, steps, context),
        "no_invented_injuries": S.injury_claims(answer, statuses),
        "tool_errors": (sum("error" in s["result"] for s in steps), "tool calls that returned an error"),
    }
    try:
        verdict, why = S.judge(judge_chat, item["question"], steps, answer, context=out["messages"][0]["content"])
    except Exception as ex:          # noqa: BLE001 - a judge failure must not stop the evaluation
        verdict, why = None, f"judge failed: {ex}"
    res["judge_grounded"] = (None if verdict is None else bool(verdict.get("grounded")), why)
    res["judge_helpfulness"] = (None if verdict is None else verdict.get("helpfulness"), why)
    return res


rows, run_at = [], datetime.now(timezone.utc)
for model in MODELS:
    tools = T.FplTools(data, team_id=int(TEAM_ID), fpl_get=fpl_get)
    bot = A.FplAgent(A.databricks_llm(model, client=w), tools)
    with mlflow.start_run(run_name=f"agent_eval {model}") as run:
        mlflow.log_params({"model": model, "judge": JUDGE, "questions": len(golden), "next_gw": data.next_gw,
                           "xpts_model_version": str(data.xpts["model_version"].iloc[0])})
        for item in golden:
            tools.moves = {"transfers": [], "chip": None}   # each question starts fresh (no moves from earlier ones)
            try:
                out = bot.run([{"role": "user", "content": item["question"]}])
                trace_id = mlflow.get_last_active_trace_id()
            except Exception as ex:   # noqa: BLE001 - e.g. endpoint rate limit: record and continue
                out = {"answer": f"AGENT ERROR: {ex}", "steps": [], "usage": {}, "seconds": None,
                       "messages": [bot.system_message()]}
                trace_id = None
            res = score(item, out)
            for name, (value, why) in res.items():
                if value is not None and trace_id:
                    mlflow.log_feedback(trace_id=trace_id, name=name, value=value, rationale=why,
                                        source=JUDGE_SRC if name.startswith("judge") else CODE)
            rows.append({"run_at": run_at, "model": model, "question_id": item["id"],
                         "category": item["category"], "question": item["question"], "answer": out["answer"],
                         "tools": [s["tool"] for s in out["steps"]], "seconds": out["seconds"],
                         "llm_calls": out["usage"].get("llm_calls"),
                         "prompt_tokens": out["usage"].get("prompt_tokens"),
                         "completion_tokens": out["usage"].get("completion_tokens"),
                         "trace_id": trace_id, "mlflow_run_id": run.info.run_id,
                         **{k: (None if v is None else float(v)) for k, (v, _) in res.items()},
                         "rationales": json.dumps({k: why for k, (_, why) in res.items()})})
            print(f"{model} {item['id']}: " + ", ".join(f"{k}={v}" for k, (v, _) in res.items() if v is not None))
        df = pd.DataFrame([r for r in rows if r["model"] == model])
        metrics = {f"{k}_mean": df[k].dropna().mean() for k in
                   ["tool_use", "args_match", "quotes", "refusal", "advice_consistency", "grounded_numbers",
                    "no_invented_injuries", "judge_grounded", "judge_helpfulness", "tool_errors",
                    "seconds", "llm_calls", "prompt_tokens", "completion_tokens"]}
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if pd.notna(v)})
        mlflow.log_table(df.drop(columns=["run_at"]).astype({"tools": str}), artifact_file="eval_results.json")

# COMMAND ----------

# MAGIC %md ## Save + compare models

# COMMAND ----------

results = spark.createDataFrame(pd.DataFrame(rows).astype({"tools": str}))
(results.write.mode("append").option("mergeSchema", "true")
    .option("comment", "Agent golden-set evaluation: one row per (run_at, model, question). Written by "
                       "src/agent/evaluate_agent.py. Score columns: 1/0 pass, 0-1 share, None = not applicable.")
    .saveAsTable(f"{CATALOG}.ml.agent_eval"))
results.createOrReplaceTempView("r")
summary = spark.sql("""
  SELECT model, count(*) AS questions,
         round(avg(tool_use), 3) AS tool_use, round(avg(args_match), 3) AS args_match,
         round(avg(quotes), 3) AS quotes, round(avg(refusal), 3) AS refusal,
         round(avg(advice_consistency), 3) AS advice, round(avg(grounded_numbers), 3) AS grounded_numbers,
         round(avg(no_invented_injuries), 3) AS no_invented_injuries, round(avg(judge_grounded), 3) AS judge_grounded,
         round(avg(judge_helpfulness), 2) AS helpfulness, round(avg(seconds), 1) AS avg_seconds,
         round(percentile(seconds, 0.9), 1) AS p90_seconds, round(avg(prompt_tokens + completion_tokens)) AS avg_tokens
  FROM r GROUP BY model ORDER BY judge_grounded DESC, tool_use DESC
""")
display(summary)
dbutils.notebook.exit(json.dumps([r.asDict() for r in summary.collect()], default=str))
