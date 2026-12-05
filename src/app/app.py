"""FPL Agent - Streamlit app (runs as a Databricks App; also runs on a laptop with a Databricks CLI profile).

Two tabs:
  * "This week's plan": the optimiser's recommendation for your team (transfers, chip, XI, captain, bench),
    checked against your live FPL team and re-planned if anything changed.
  * "Ask the agent": chat with the tool-calling agent (same code the golden-set evaluation scores).

Settings come from environment variables (set in src/app.yaml, filled in by the Asset Bundle):
  DATABRICKS_WAREHOUSE_ID  SQL warehouse used to read the fpl tables
  FPL_LLM_ENDPOINT         model serving endpoint for the agent
  FPL_CATALOG              Unity Catalog catalog (default "fpl")
The FPL team id is typed in the sidebar (never stored in the repo); ?team=<id> in the URL pre-fills it.
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "agent"))
import agent as A  # noqa: E402
import fpl_data  # noqa: E402
import tools as T  # noqa: E402

CATALOG = os.environ.get("FPL_CATALOG", "fpl")
WAREHOUSE = os.environ.get("DATABRICKS_WAREHOUSE_ID", "")
ENDPOINT = os.environ.get("FPL_LLM_ENDPOINT", A.DEFAULT_ENDPOINT)
POS_ORDER = {"GKP": 0, "DEF": 1, "MID": 2, "FWD": 3}
EXAMPLES = ["What should I do this week?", "Who should I captain?",
            "Which cheap midfielders (under £6m) look best for the next 5 gameweeks?",
            "What if I keep my squad and use no chip?"]

st.set_page_config(page_title="FPL Agent", page_icon="⚽", layout="wide")


# ---- shared resources (one copy for the whole app, refreshed hourly) ------------------------------------------
@st.cache_resource(ttl=3600, show_spinner="Loading players, fixtures and xPts…")
def load_data():
    """All tables the tools read, loaded once into memory (a few MB). Refreshed every hour."""
    return fpl_data.FplData.load(fpl_data.sql_via_warehouse(WAREHOUSE), CATALOG), time.time()


@st.cache_resource
def http():
    s = requests.Session()
    s.headers.update({"User-Agent": "fpl-agent-portfolio/0.1 (personal, non-commercial)"})
    return s


def fpl_get(path):
    r = http().get(f"https://fantasy.premierleague.com/api/{path}", timeout=30)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=3600, show_spinner=False)
def team_name(team_id):
    try:
        e = fpl_get(f"entry/{team_id}/")
        return f"{e['name']} ({e['player_first_name']} {e['player_last_name']})"
    except Exception:   # noqa: BLE001 - unknown id or FPL API down
        return None


# ---- per-visitor state ------------------------------------------------------------------------------------------
def session_tools(team_id, data, loaded_at):
    """One FplTools per browser session and team: it remembers moves the user reported ("I've already sold X")."""
    key = (team_id, loaded_at)
    if st.session_state.get("tools_key") != key:
        st.session_state.tools = T.FplTools(data, team_id=team_id, fpl_get=fpl_get)
        st.session_state.tools_key = key
        st.session_state.plan = None
    return st.session_state.tools


def cards_table(cards, gw, captain=None, vice=None):
    rows = []
    for c in cards:
        role = " (C)" if c["name"] == captain else " (V)" if c["name"] == vice else ""
        flag = "" if "status" not in c else f"⚠️ {c.get('chance_of_playing') or 0}%: {c.get('news', '')}"
        rows.append({"Player": c["name"] + role, "Pos": c["position"], "Team": c["team"], "Price £m": c["price"],
                     f"xPts GW{gw}": c.get(f"xpts_gw{gw}"), "xPts next 5": c["xpts_next_5"],
                     "Fixture": ", ".join(c.get(f"gw{gw}_fixtures", [])), "Availability": flag})
    return pd.DataFrame(rows)


def show_plan(plan):
    gw = plan["gameweek"]
    st.caption(plan.get("source", ""))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Expected points GW{gw}", plan["expected_points_after_hits"],
              help="Starting XI + captain bonus, minus 4 per hit. Bench counts too with Bench Boost.")
    if "expected_points_if_no_changes" in plan:
        c2.metric("If you change nothing", plan["expected_points_if_no_changes"])
    c3.metric("Chip", plan["chip"] or "None")
    c4.metric("Hits", plan["hits"], help="Transfers beyond your free ones cost 4 points each.")

    st.subheader("Transfers")
    if plan["transfers"]:
        st.dataframe(pd.DataFrame([{"Out": t["out"]["name"], "Out £m": t["out"].get("selling_price", t["out"]["price"]),
                                    "In": t["in"]["name"], "In £m": t["in"]["price"], "In team": t["in"]["team"],
                                    "xPts gain (next 5)": t["xpts_next_5_gain"]} for t in plan["transfers"]]),
                     hide_index=True, use_container_width=True)
        st.caption(f"Bank after transfers: £{plan['bank_after_transfers']:.1f}m")
    else:
        st.write("No transfers: roll the free transfer.")

    st.subheader(f"Starting XI: captain {plan['captain']}, vice {plan['vice_captain']}")
    st.dataframe(cards_table(plan["starting_xi"], gw, plan["captain"], plan["vice_captain"]),
                 hide_index=True, use_container_width=True)
    st.subheader("Bench (in order)")
    st.dataframe(cards_table(plan["bench_in_order"], gw), hide_index=True, use_container_width=True)

    if plan.get("chip_evaluations"):
        with st.expander("Why this chip decision?"):
            st.caption(plan.get("chip_note", ""))
            st.dataframe(pd.DataFrame(plan["chip_evaluations"]), hide_index=True, use_container_width=True)
    if plan.get("later_gameweeks_tentative"):
        with st.expander("Tentative plan for later gameweeks (re-planned every week)"):
            st.dataframe(pd.DataFrame(plan["later_gameweeks_tentative"]).astype(str), hide_index=True)


# ---- page -------------------------------------------------------------------------------------------------------
st.title("⚽ FPL Agent")
if not WAREHOUSE:
    st.error("DATABRICKS_WAREHOUSE_ID is not set (see src/app.yaml).")
    st.stop()

with st.sidebar:
    team_text = st.text_input("Your FPL team ID", value=st.query_params.get("team", ""),
                              help="The number in your FPL points page URL: fantasy.premierleague.com/entry/<ID>/…")
    data, loaded_at = load_data()
    st.caption(f"Next gameweek: **GW{data.next_gw}**, deadline {str(data.next_deadline)[:16]} UTC  \n"
               f"xPts scored: {str(data.xpts['scored_at'].max())[:16]} UTC  \n"
               f"Model: `{ENDPOINT.replace('databricks-', '')}`")
    if st.button("Reload data", help="Data is cached for an hour; reload after a new scoring run."):
        load_data.clear()
        st.rerun()

if not team_text.strip().isdigit():
    st.info("Enter your FPL team ID in the sidebar to get your plan and chat about your team.")
    st.stop()

team_id = int(team_text.strip())
st.query_params["team"] = str(team_id)
name = team_name(team_id)
if name is None:
    st.error(f"FPL doesn't know team {team_id}: check the ID.")
    st.stop()
tools = session_tools(team_id, data, loaded_at)

with st.sidebar:
    st.success(name)
    if tools.moves["transfers"] or tools.moves["chip"]:
        made = tools._moves_summary(tools._need_team()[1]) or {}
        st.markdown("**Moves you told me about:**  \n" + "  \n".join(
            made.get("transfers_already_made", []) +
            ([f"Chip: {made['chip_already_active']}"] if made.get("chip_already_active") else [])))
        if st.button("Forget these moves"):
            tools.moves = {"transfers": [], "chip": None}
            st.session_state.plan = None
            st.rerun()
    st.caption("Recommendations only: make transfers yourself on the FPL site.")

PLAN, CHAT = "This week's plan", "Ask the agent"
# a remembered selector (not st.tabs): tabs jump back to the first one every time the page reruns after an answer
page = st.segmented_control("View", [PLAN, CHAT], default=PLAN, key="page", label_visibility="collapsed") or PLAN

if page == PLAN:
    left, right = st.columns([1, 4])
    if left.button("Re-plan now", help="Runs the optimiser again (about a minute), testing every chip."):
        st.session_state.plan = None
        st.session_state.force_replan = True
        tools._team = None                 # re-read the live team from FPL too
    if st.session_state.get("plan") is None:
        with st.spinner("Checking your live team and the saved plan… (a re-plan takes about a minute)"):
            try:
                if st.session_state.pop("force_replan", False):
                    st.session_state.plan = {"source": "re-planned just now (you asked)",
                                             **tools.run_optimizer(chip="auto")}
                else:
                    st.session_state.plan = tools.get_recommendation()
            except Exception as ex:   # noqa: BLE001
                st.session_state.plan = {"error": str(ex)}
    plan = st.session_state.plan
    if "error" in plan:
        st.error(plan["error"])
    else:
        show_plan(plan)

else:
    st.caption("Tell me about moves you've already made (\"I've sold Saka for Palmer\", \"I've played my Bench "
               "Boost\"): FPL hides them until the deadline, so I can't see them otherwise.")
    history = st.session_state.setdefault("history", [])
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("steps"):
                with st.expander(f"How I got this ({len(msg['steps'])} tool call{'s' if len(msg['steps']) > 1 else ''}, {msg['seconds']:.0f} s)"):
                    for s in msg["steps"]:
                        st.markdown(f"**{s['tool']}** `{s['arguments']}`")
                        st.json(s["result"], expanded=False)

    cols = st.columns(len(EXAMPLES))
    clicked = next((q for c, q in zip(cols, EXAMPLES) if c.button(q, use_container_width=True)), None) \
        if not history else None
    question = st.chat_input("Ask about your team, players, fixtures or chips") or clicked
    if question:
        history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking (checking your team and running tools)…"):
                bot = A.FplAgent(A.databricks_llm(ENDPOINT), tools)
                before = dict(tools.moves)
                try:
                    out = bot.run([{"role": m["role"], "content": m["content"]} for m in history])
                    reply = {"role": "assistant", "content": out["answer"], "steps": out["steps"],
                             "seconds": out["seconds"]}
                except Exception as ex:   # noqa: BLE001 - e.g. endpoint rate limit
                    reply = {"role": "assistant", "content": f"Sorry, something went wrong: {ex}"}
        history.append(reply)
        if tools.moves != before:          # moves reported in chat change the plan tab too
            st.session_state.plan = None
        st.rerun()
    if history and st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()
