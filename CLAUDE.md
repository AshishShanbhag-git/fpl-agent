# CLAUDE.md — FPL Agent on Databricks

Project goals, architecture and constraints: see [Introduction.md](Introduction.md). This file tracks **current state**.
The owner is a beginner with tech setup: explain *why* each step is done, define jargon, give click-by-click steps.

## Environment facts (verified)
- Databricks **Free Edition**, serverless only. Workspace auth via CLI profile `DEFAULT` (never commit `~/.databrickscfg`).
- Outbound internet from serverless works for: `fantasy.premierleague.com`, `raw.githubusercontent.com`, PyPI,
  `allaboutfpl.com`, `www.fplwire.com`, `www.fantasyfootballpundit.com`. **No GitHub Actions** are used; all fetching runs as Databricks Job tasks.
- Free Edition cannot create catalogs via CLI/bundle → catalog `fpl` was created once with SQL `CREATE CATALOG fpl`.
- SQL warehouse for ad-hoc queries: "Serverless Starter Warehouse" (`f3ca550bf3bcd5c5`).
- Everything else is in the Asset Bundle (`databricks.yml`, `resources/*.yml`), single target `prod`.

## Commands
```powershell
databricks bundle validate; databricks bundle deploy
databricks bundle run fpl_ingest                 # scheduled every 6h (00:15/06:15/12:15/18:15 Europe/London)
databricks bundle run fpl_bronze                 # the "fpl-transform" pipeline only (resource key kept as fpl_bronze)
databricks bundle run fpl_backfill_history       # past seasons from vaastav (manual)
databricks bundle run fpl_tips_backfill          # tip articles from sitemaps (manual)
databricks bundle run fpl_xpts_eval              # score xPts baselines -> fpl.ml.xpts_eval (manual)
databricks bundle run fpl_xpts_train             # train LightGBM, log to MLflow, register fpl.ml.xpts (manual)
databricks bundle run fpl_optimise --params team_id=<id>   # transfers/chip/lineup for one team (manual)
databricks bundle run fpl_agent_eval --params "team_id=<id>,models=a;b;c"   # agent golden-set eval (';' separates lists)
databricks bundle run fpl_agent_app             # (re)deploy + start the Streamlit app; stop it in Compute > Apps when idle
python -m unittest discover -s tests -v          # unit tests (pure Python, run locally)
```

## Jobs & pipeline
- `fpl-ingest` (scheduled): `fetch_fpl_api` → `fetch_element_summaries` (once/UTC day); `fetch_tips` (independent);
  → `transform` (run_if ALL_DONE) = pipeline `fpl-transform` (bronze + silver + gold, serverless, triggered)
  → `score_xpts` (skips when inputs unchanged; `force=true` to rescore).
- `fpl-backfill-history`, `fpl-tips-backfill`: manual, each ends with the same `transform` pipeline task.
- Only one pipeline update can run at a time: don't trigger jobs concurrently.
- **Check freshness before advising** (max `scored_at` in gold.xpts, last GW in silver.player_gw_history): no scheduled
  run happened 2026-12-11 → 12-29 although the schedule was UNPAUSED (app status: "stopped due to workspace or account
  status", so probably a Free Edition workspace pause; unconfirmed). Running `fpl_ingest` by hand recovered GW15-17.

## Tables (catalog `fpl`)
| Layer | Table | Grain / notes |
|---|---|---|
| raw | Volume `raw.landing` | FPL API + vaastav files, timestamped, `prevent_destroy` |
| raw | Volume `raw.tips_landing` | **PRIVATE** tip-article JSON (full text), `source=<name>/dt=<date>/` |
| bronze | `bootstrap_static`, `fixtures`, `element_summary` | raw JSON text columns + `_source_file`, `_snapshot_ts`, `_ingested_at` |
| bronze | `vaastav_merged_gw`, `vaastav_players`, `vaastav_teams` | past seasons 2020-21..2025-26, column `season` |
| bronze | `tip_articles_raw` | **PRIVATE**, one row per fetched article version; never expose `text` |
| silver | `player_snapshots` | (season, player_id, snapshot_ts); streaming; price £m, status, news, transfers_in_event, selected_by_percent |
| silver | `news_snapshots` | change log of status/news/chance_of_playing |
| silver | `players`, `teams`, `gameweeks`, `fixtures` | current state (latest snapshot) |
| silver | `player_gw_history` | (season, player_id, fixture_id); 2020-21 → now; price, minutes, points, xG, transfers, selected |

| gold | `player_gw_features` | (season, player_id, gameweek); training rows 2020-21 → last finished GW + `is_future` rows for next 5 GWs; features as of `feature_as_of_gw` (< gameweek, enforced by expect_or_fail); targets `target_points`, `target_minutes` |
| gold | `xpts`, `xpts_history` | Delta tables written by `score_xpts` (not the pipeline): (season, player_id, gameweek) xpts for next 5 GWs + web_name, position, team_id, n_fixtures, model_version, features_hash, scored_at; history = every scoring run appended |
| gold | `recommendations` | one row per optimiser run (team_id, gameweek): transfers, chip, XI, captain, bench, xPts, plan_json, chip_evaluations_json. Written by `plan_gameweek.py` |
| ml | `agent_eval` | (run_at, model, question_id): answer, tools, seconds, tokens, scores (1/0 or 0-1, NULL = n/a), rationales JSON, trace_id, mlflow_run_id. Appended by `evaluate_agent.py` |
| ml | `xpts_eval` | (model, season, split, subset, segment) metrics: mae, rmse, pearson, spearman, top1/top10 actual + oracle. Each model's job deletes its own rows then appends |

Keys: player ids are reused across seasons → always join on `(season, player_id)`; `player_code` is stable.
Season label from a timestamp: Jul–Jun, e.g. `2026-27`.

## Roadmap decision (2026-11-26)
Build the **xPts model first**, then resume Tipster Phases 2–4 as an enhancement to it (tip consensus as a model feature).
Tip collection (Phase 1) keeps running on the 6-hourly schedule meanwhile, so tip history keeps accumulating.

## xPts model progress
- Step 1 (2026-11-26) done: `gold.player_gw_features` in `src/pipelines/gold.py` (same pipeline). ~167k training rows, 3,370 prediction rows.
  Simple baselines on training rows: MAE ≈ 1.03–1.28 for "points_avg5", corr ≈ 0.46–0.50; predicting 0 gives MAE ≈ 1.10–1.41
  because most rows are non-playing squad players. **Step 2 must evaluate on relevant players too** (e.g. minutes_avg5 > 0 / starters),
  not only all rows.
- Not in features yet: availability (status / chance_of_playing) exists only from 2026-11-25 → apply as a current-season adjustment.
- Step 2 (2026-11-26) done: `src/ml/evaluate_baselines.py` (job `fpl-xpts-eval`) + `src/ml/metrics.py` (tested).
  Splits: train 2020-21..2024-25, valid 2025-26, test = current season. Segments (pre-GW info only): all /
  relevant (minutes_avg5 > 0) / regular (played60_rate5 >= 0.6). **Best baseline = weighted_form**
  (0.6·avg3 + 0.4·avg5, blended with prev-season pts/GW for the first 5 GWs, × n_fixtures).
  Bars for step 3 (relevant, valid 2025-26): MAE 1.976, RMSE 2.93, Spearman 0.44, top-10 actual 4.18 (oracle 12.9),
  captain (top-1) 4.59. Test 2026-27 relevant: MAE 1.91, Spearman 0.44.
- **vaastav `xP` is look-ahead** (recorded after the GW: corr with same-GW points 0.6 vs 0.2 with next GW; picks
  a ~11-pt captain every week). Never use it as a feature or baseline. FPL `ep_next` baseline comes only from our
  own pre-deadline snapshots (from GW12 2026-27 on); `fpl_xp` rows appear in xpts_eval once GW12 finishes.
- Ranking metrics for constant predictions (`zero`) are tie-break noise; ignore them.
- Step 3 (2026-11-26) done: `src/ml/train_xpts.py` (job `fpl-xpts-train`, lightgbm 4.5.0), model `lgbm_pos` in
  xpts_eval. Shared scoring in `src/ml/evaluation.py` (both notebooks use it). Protocol: tune 6-setting grid per
  position on valid by **RMSE** (xPts = mean, so RMSE not MAE), early stopping; retrain on train+valid with 1.1×
  trees; predict test once. Train-season rows in xpts_eval are in-sample (ignore).
  Relevant players: valid 2025-26 MAE 1.78 / RMSE 2.67 / Spearman 0.53 / captain 5.16 / top-10 5.01 (baseline
  1.98 / 2.93 / 0.44 / 4.59 / 4.18); test 2026-27 MAE 1.77 / RMSE 2.61 / Spearman 0.55 / captain 7.0 / top-10 5.07.
  Calibrated (mean pred ≈ mean actual). Top features: last_minutes, minutes_avg3 (playing time ≈ 55-70% of gain),
  then selected, price, n_fixtures, points_avg3. Valid 2025-26 under-predicts relevant by ~0.15: DC points were new
  that season (train-only model couldn't learn them; the final model includes 2025-26).
- Ideas not done yet: separate minutes model (P(plays 60)) × points-given-minutes; availability adjustment from
  status/chance_of_playing for the current season.
- Steps 4-5 (2026-11-26) done: `resources/ml.yml` defines MLflow experiment `/Users/<me>/fpl-xpts` and UC model
  `fpl.ml.xpts` (prevent_destroy). `train_xpts.py` logs a parent run (params, 31 valid/test metrics, feature
  importance, eval rows CSV) + one child run per grid setting; registers a pyfunc (`src/ml/xpts_model.py`: 4 boosters
  stored as LightGBM text, routed by `position`; input = position + features, output column `xpts`).
  Alias `champion` moves only if `valid_relevant_rmse` ≤ current champion's. Reload check: registered version must
  reproduce notebook predictions (max diff < 1e-6). v1 = champion (valid_relevant_rmse 2.6716, diff 0).
  mlflow-skinny 2.22.0 pinned in the notebook. gold.player_gw_features is a materialized view (no DESCRIBE HISTORY)
  → a data fingerprint ("N rows to <season> GW<n>") is logged instead of a table version.
- Step 6 (2026-11-26) done: `src/ml/score_xpts.py` = task `score_xpts` in `fpl-ingest` (after transform).
  Fingerprint (count + decimal sum of xxhash64 of future feature rows) + champion version are checked first with
  Spark + Databricks SDK only; unchanged → exits before `%pip` (most runs). Writes `gold.xpts` (overwrite) and
  appends `gold.xpts_history`. Model signature is explicit: position string + every feature optional double
  (v1 had an inferred strict signature that rejected int columns → v2 retrained, now champion, same scores).
  Scoring also casts inputs to double. First run: 3,370 rows GW12-16; GW12 top: Virgil, Gabriel, Haaland ≈ 5.3.
- Compute (system.billing.usage): fpl-ingest notebooks ≈ 0.08-0.09 DBU/day, pipeline ≈ 0.5 DBU/day
  (1.4 on build day); ad-hoc warehouse SQL was the biggest consumer (3.4 DBU on 2026-11-25).
- **Model v3 (2027-01-01, champion)** after 4 below-average GWs (GW15-18). Diagnosis: predictions calibrated overall but
  ~0.3-0.5 too high for players rated 3.5-4.5; top-15 by ownership beat our top-15 in each of GW15-18; no planning/ingest
  for GW16-17; the GW18 Free Hit scored 46 vs ~67 for the no-chip plan (predicted edge was only +3.9: mostly variance).
  New features in gold: `exp_gf/exp_ga/exp_cs` (team strength: 70% xG + 30% goals, half-life 10 matches, shrunk to 1.4,
  x opponent x home) and crowd shares `own_last/net_last` (last GW) + `own_now/net_now` (target GW's deadline values;
  future rows = latest snapshot). Raw `selected`/`last_net_transfers` are no longer model inputs.
  Backtest (train on earlier seasons only; 2024-25, 2025-26, 2026-27): relevant RMSE 2.536/2.678/2.651 ->
  2.512/2.659/2.636; budget-XI points +3.9 +- 1.4 per GW, but only +1.6 +- 1.3 among players who did play (live
  planner already knows injuries) -> expect roughly +1-2 pts/GW, not proven. Registered valid RMSE 2.6716 -> 2.650.
  Tried, no gain: 10-GW/EWMA player form. Crowd features change every snapshot, so `score_xpts` now really rescores
  every 6 h instead of skipping. Known overlap: doubtful players are marked down by the crowd and by availability.
- xPts model is complete. Next: the optimiser (needs owner's FPL team ID), then agent/app, then Tipster Phases 2-4.

## Optimiser requirements (owner, 2026-11-26)
The agent must give, each gameweek, **(1) transfers / chip advice starting from the owner's actual squad** and
**(2) the best lineup** (XI, captain, vice, bench order) for the resulting squad. Not a fresh "best team" each week.
Design: ILP (PuLP) over a 3–5 GW horizon using `gold.xpts`; inputs = current squad, selling prices, bank, free transfers,
chips left (two sets; first set expires at the GW19 deadline). Hits cost −4 per extra transfer. Only the first GW of the
plan is recommended; re-plan every week. Chips are evaluated by re-solving with each chip (WC/FH = squad unconstrained,
BB = bench counts, TC = captain ×3) and recommended only if the gain beats a keep-it threshold.
Squad data: public `entry/{team_id}/event/{gw}/picks/` + `entry/{team_id}/transfers/` (purchase prices → selling prices).

## Optimiser progress
- Built 2026-11-26: `src/optimiser/fpl_entry.py` (pure: selling prices, FT replay, chips per half, Free Hit revert),
  `src/optimiser/solver.py` (PuLP 2.9.0 / CBC ILP; tests in `tests/test_optimiser.py`), notebook
  `src/optimiser/plan_gameweek.py` = job `fpl-optimise` (manual; `team_id` is a run parameter, never commit it).
- Solver: squad/start/captain/buy/sell binaries per GW, bank, `free` (FTs used) + `hits` + `ft` integers;
  objective = Σ decay^i·(XI xPts + captain + 0.1·bench − 4·hits) + 1.5·FTs left at the end. Decay 0.9.
  Pool pruned to owned + top/cheapest per position (~140 players): 21 solves (base + 4 chips × 5 GWs) ≈ 40 s.
- Bench Boost week: all 15 score so the ILP is indifferent about starters → `best_xi()` re-picks the XI by
  xPts after solving (points unchanged; right XI if the user skips the chip).
- Chips: re-solve with each chip in each horizon GW; play now if gain ≥ KEEP_VALUE (WC 12, FH 8, BB 10, TC 6)
  × `keep_scale()` and no later horizon GW is better. One chip max. keep_scale = (1 − chips_left / weeks_left)
  × min(1, (weeks_left − 1) / horizon): since 2026-12-29 the bar also shrinks once the expiry is inside the horizon
  (before, a Free Hit worth +3.1 at GW18 vs +0.7 at GW19 was "kept" against a bar of 4.0; now 0.8 → PLAY).
- Availability: xPts × chance_of_playing (or status d=0.5, i/s=0) for GW1, half-way back in GW2, full from GW3;
  `u`/`n` stay 0. Live bootstrap-static is used for prices/status.
- FT rules assumed from 2025-26 (bank ≤ 5, WC/FH keep FTs, no +1 that week); `free_transfers` param overrides.
  Picks are public only after a deadline → transfers already made for the coming GW are invisible.
- First run 2026-11-26 on the owner's team (id passed at run time; not in repo): read 2 FTs, £0.9m, chips WC/FH/BB left
  (TC used GW3); recommended Wildcard (+23.2 xPts over GW12-16 vs best no-chip plan; bar 7.5). ~70 s per run.

## Agent progress
- Plan (owner said "build agent" 2026-11-27): step 1 tools + loop (done), step 2 MLflow tracing + golden-set eval (done),
  step 3 Streamlit Databricks App (done).
- LLMs on this workspace (Foundation Model APIs, pay-per-token, no Claude): gpt-oss-120b/20b, llama-4-maverick,
  llama-3-3-70b, llama-3-1-8b, qwen35-122b, qwen3-next-80b, gemma-3-12b; all four tested can tool-call.
  gpt-oss-120b (returns content as a list of reasoning/text blocks → `text_of`).
- Step 1 (2026-11-27) done: `src/agent/fpl_data.py` (loads players/xpts/fixtures/gameweeks/30-day news once into
  pandas via warehouse or Spark; forgiving name match incl. "Bruno Fernandes" → B.Fernandes), `src/agent/tools.py`
  (get_my_squad, get_recommendation, run_optimizer with must_have/exclude/chip/free_transfers/horizon, get_player,
  top_players, get_fixtures, get_news; errors returned as {"error"}), `src/agent/agent.py` (loop, max 8 steps, one
  retry on empty answer, strict grounding prompt). Tests: `tests/test_agent.py` (fake data + scripted LLM).
  Shared `src/optimiser/inputs.py` (fetch_team, availability, build_players) used by notebook + tools.
- Step 2 (2026-12-04): MLflow tracing in `agent.py` (spans: AGENT / CHAT_MODEL / TOOL; no-op without mlflow;
  unit tests call `mlflow.tracing.disable()`), usage = llm_calls + tokens + seconds per answer.
  `eval/golden_set.yml` = 36 questions, 9 categories, expectations instead of fixed answers (data changes weekly).
  `src/agent/scorers.py` (tested): tool_use, args_match, quotes, refusal, advice_consistency ([captain, transfers,
  xi]), grounded_numbers (answer numbers vs tool numbers; ints <= 15 skipped; sum/diff of two = "derived"),
  no_invented_injuries (injury words + player with status 'a'), LLM judge (default llama-3-3-70b, not a candidate).
  `src/agent/evaluate_agent.py` = job `fpl-agent-eval` (mlflow 3.17.2): one MLflow run per model in experiment
  `/Users/<me>/fpl-agent`, every question a trace with scores logged as assessments (`mlflow.log_feedback`),
  summary metrics `<scorer>_mean`, rows appended to `ml.agent_eval`. Run `fpl-optimise` first so
  `get_recommendation` is for the current GW.
- Smoke test findings: scorer bugs (curly apostrophe in "can’t"; advice checked parts the question didn't ask) and a
  real agent error the LLM judge missed (plan answer dropped 1 of 3 transfers and kept the sold player in the XI)
  → code checks + judge together; prompt now says to list every transfer/starter and no citation markers.
- Model comparison 2026-12-04 (36 questions, judge llama-3-3-70b): qwen35-122b best on behaviour (tool_use 1.0,
  args 1.0, refusal 1.0; 8.4 s avg, ~5k tokens); gpt-oss-120b and llama-4-maverick both skipped run_optimizer for
  "only next gameweek" (horizon=1) and failed a refusal (0.5). Judge "grounded": gpt-oss 0.92, maverick 0.89,
  qwen 0.86, but most judge/grounding misses were scorer or judge errors (fixed: markdown "**not**", "1,159",
  judge now sees the system prompt). Qwen's one real slip: invented a chip deadline date → get_my_squad now
  returns `chip_deadline` with the date. **Default model = `databricks-qwen35-122b-a10b`** (agent + eval job).
- Owner asked 2026-12-04 "does the agent check my team every time?" → added:
  (1) `get_recommendation` checks the saved plan against the live team (`_why_stale`: wrong GW, xPts re-scored,
  squad/bank/FTs/chips changed via `plan_inputs` stored in plan_json, or moves reported) and re-plans with
  chip="auto" if stale; (2) tool `set_moves_already_made(transfers=[{out,in}], chip)` → `inputs.apply_moves`
  (squad, bank, FTs, hits taken, chip removed; validates ownership/position/money/chip; Free Hit = moves not
  applied, solver re-picks the FH squad). FPL hides pre-deadline moves publicly, so the user must report them.
  Golden set now 38 questions (moves_already_made, chip_already_active). Live test OK on the owner's team.
- Qwen 38-question run 2026-12-04: tool_use 0.97, args 0.92, refusal 1.0, advice 1.0, judge grounded 1.0,
  7.1 s avg. Both misses came from the eval reusing one FplTools across questions (the chip_already_active
  Bench Boost leaked into later questions) → moves are now reset per question.
- Known slip to watch: Qwen derived "1 free transfer next week" itself (should be +1 rollover = 2); a future
  scorer/tool field could cover next week's FTs.
- Step 3 (2026-12-05) done: Streamlit Databricks App `fpl-agent` (`resources/app.yml`, source = `src/` so it can
  import agent/ + optimiser/; `src/app.yaml` start command + env, `src/requirements.txt`). View selector (not
  st.tabs, which jump back on rerun): "This week's plan" = tools.get_recommendation() (live check, auto re-plan)
  or Re-plan now; "Ask the agent" = chat with tool-call expander. Team id typed in the sidebar (?team= in the URL),
  never in the repo; one FplTools per browser session keeps reported moves. Data cached 1 h (`Reload data`).
  App service principal: CAN_USE warehouse + CAN_QUERY endpoint via bundle resources; UC read grants on
  fpl.silver + fpl.gold from `scripts/grant_app_access.sql` (run once; bronze/private tips not granted).
  App compute bills while running → stop when idle. Local run: streamlit with DATABRICKS_WAREHOUSE_ID +
  DATABRICKS_CONFIG_PROFILE=DEFAULT. Platform "security scan failed" build log line is harmless.
- Horizon fix: while a GW is being played gold.xpts still has rows for it → tools and plan_gameweek now use only
  gameweeks >= next GW that have predictions.
- Lesson from first live test: when a tool returned only names, gpt-oss invented fixtures, xPts and positions.
  Fix = tools return full player "cards" (team name, position, price, xPts, fixture text, status) so nothing is
  missing. Keep this rule for new tools.

## Tipster Accuracy feature (spec pasted by owner on 2026-11-26)
Phased; **stop after each phase and wait for go-ahead**. Copyright: raw text only in private bronze; silver/gold/app
store tip facts + URL only. No look-ahead: a tip counts only if `published_at < deadline` of its gameweek.

### Phase 1: Sources & ingestion (bronze) — built 2026-11-26
- Sources approved after robots.txt + terms review: `allaboutfpl` (RSS + sitemap backfill), `fplwire` (RSS + sitemap),
  `ffpundit` (snapshot pages rewritten weekly; published_at = fetched_at; no backfill). Config: `config/tip_sources.yml`.
- Rejected: fantasyfootballscout + fantasyfootballcommunity (terms 6.6 forbid automated extraction), fantasyfootballfix
  (data reuse forbidden), sportskeeda/skysports (block AI crawlers), planetfpl (TLS error). Inactive/unclear: evening_standard, goal.
- Code: `src/tips/tiplib.py` (pure logic, tested in `tests/test_tiplib.py`), `src/tips/fetch_tips.py` (notebook, trafilatura 2.0.0),
  `scripts/check_robots.py`. Spec deviation (approved by owner): fetching runs in Databricks, not GitHub Actions.
- published_at priority: RSS pubDate > HTML article:published_time/JSON-LD (date-only → 23:59:59 UTC) > sitemap lastmod;
  snapshot pages use fetch time.

- Landing JSON fields: source, url, title, season, published_at, published_at_source, fetched_at, gw_guess, gw_in_title,
  flags (`stale_snapshot`, `previous_season`), discovery_method, extractor, text, content_hash.
- Result 2026-11-26: bronze `tip_articles_raw` = 169 rows (allaboutfpl 137, fplwire 29, ffpundit 3); 116 from 2026-27,
  53 older (2023-2025, found via sitemaps). This season, gw_guess agrees with the GW in the title for all but 1 (a stale ffpundit page).

### Open issues
- First 169 bronze rows were written before the season/flags fix: older-season rows carry `gw_guess=1`. **Silver must
  recompute gameweek from published_at + deadlines per season** (never trust bronze gw_guess) and drop `stale_snapshot` rows.
- 53 previous-season articles could be scored against vaastav history (would need past-season deadlines). Optional.
- One allaboutfpl URL has two versions in bronze (re-fetched before the URL de-dup fix); silver should keep the earliest per URL.
- Only 3 active sources → small leaderboard; owner may request permission from FFScout etc. to add more.
- `ffpundit` history exists only from 2026-11-26 and depends on fetching before each deadline (6-hourly schedule).
- FPL "most captained" per GW exists only in bronze `bootstrap_static.events`; Phase 3 needs a new table (don't modify `silver.gameweeks`).
- `ai_query()` availability on Free Edition not yet tested (Phase 2).
- Phase 4 depends on the xPts model, agent and app, which don't exist yet.
