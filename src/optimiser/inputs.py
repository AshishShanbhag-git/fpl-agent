"""Build the solver's inputs for one FPL team. Shared by the fpl-optimise notebook and the agent's tools.

`get(path)` fetches an FPL API path (e.g. "bootstrap-static/") and returns JSON; it's injected so this module has
no network code of its own and can be tested with fake data.
"""

import fpl_entry as E

POS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
# chance_of_playing_next_round is often blank; then use the status letter: a=available, d=doubtful, i=injured,
# s=suspended, u=unavailable (left the club / loan), n=not available.
STATUS_FACTOR = {"a": 1.0, "d": 0.5, "i": 0.0, "s": 0.0, "u": 0.0, "n": 0.0}


def fetch_team(get, team_id):
    """Live bootstrap + the team's history, transfers and current squad picks -> (boot, state, chips, next_gw)."""
    boot = get("bootstrap-static/")
    history = get(f"entry/{team_id}/history/")
    transfers = get(f"entry/{team_id}/transfers/")
    picks = get(f"entry/{team_id}/event/{E.squad_event(history)}/picks/")
    elements = {e["id"]: e for e in boot["elements"]}
    now_cost = {p: e["now_cost"] for p, e in elements.items()}
    start_price = {p: e["now_cost"] - e["cost_change_start"] for p, e in elements.items()}
    state = E.starting_state(history, picks, transfers, now_cost, start_price)
    next_gw = next(ev["id"] for ev in boot["events"] if ev["is_next"])
    if next_gw != state["next_gw"]:
        raise RuntimeError(f"team history ends at GW{state['next_gw'] - 1} but the next GW is {next_gw}")
    state["chips"] = E.chips_available(history, next_gw)
    state["last_chip_gw"] = E.last_gw_for_chips(next_gw)
    return boot, state


def apply_moves(state, boot, transfers=(), chip=None):
    """Apply moves the manager already made for the coming gameweek.

    FPL's public API only shows a team's picks after each deadline, so transfers made (or a chip activated) since
    the last deadline are invisible to us. The manager tells the agent instead; we update a copy of the state.
    transfers: [(out_id, in_id)]. chip: "wildcard" | "freehit" | "bboost" | "3xc" activated for this gameweek.
    Returns a new state with "active_chip", "moves_made", "hits_taken"; raises ValueError for impossible moves.
    """
    cost = {e["id"]: e["now_cost"] for e in boot["elements"]}
    ptype = {e["id"]: e["element_type"] for e in boot["elements"]}
    st = {**state, "squad": list(state["squad"]), "selling_price": dict(state["selling_price"]),
          "chips": list(state["chips"]), "active_chip": None, "moves_made": [], "hits_taken": 0}
    if chip:
        if chip not in st["chips"]:
            raise ValueError(f"chip {chip} is not available (chips left: {st['chips']})")
        st["chips"].remove(chip)
        st["active_chip"] = chip
    if chip == "freehit":
        # Free Hit squads revert after the week; the solver re-picks the whole one-week squad anyway.
        st["moves_made"] = list(transfers)
        return st
    for out, inn in transfers:
        if out not in st["squad"]:
            raise ValueError(f"player {out} is not in the squad")
        if inn in st["squad"]:
            raise ValueError(f"player {inn} is already in the squad")
        if ptype[out] != ptype[inn]:
            raise ValueError("a transfer must swap two players of the same position")
        st["bank"] += st["selling_price"].pop(out) - cost[inn]
        st["squad"][st["squad"].index(out)] = inn
        st["selling_price"][inn] = cost[inn]
        st["moves_made"].append((out, inn))
    if st["bank"] < 0:
        raise ValueError(f"those transfers leave the bank at £{st['bank'] / 10:.1f}m")
    if chip != "wildcard":
        n = len(st["moves_made"])
        st["hits_taken"] = max(0, n - st["free_transfers"])
        st["free_transfers"] = max(0, st["free_transfers"] - n)
    return st


def plan_inputs(state):
    """What a plan depends on (stored with each saved plan, so the agent can tell if the team changed since)."""
    return {"gameweek": state["next_gw"], "squad": sorted(state["squad"]), "bank": state["bank"],
            "free_transfers": state["free_transfers"], "chips": sorted(state["chips"])}


def availability(element, i):
    """Multiplier for xPts i gameweeks ahead (0 = next GW): FPL's chance of playing, recovering over two weeks."""
    cop = element["chance_of_playing_next_round"]
    f0 = cop / 100 if cop is not None else STATUS_FACTOR.get(element["status"], 1.0)
    if element["status"] in ("u", "n"):
        return f0
    return f0 + (1 - f0) * min(i, 2) / 2


def build_players(boot, xpts, gws, squad):
    """Solver player dict from live bootstrap + model xPts {player_id: {gw: xpts}} (blank GWs already 0)."""
    players = {}
    for e in boot["elements"]:
        p = e["id"]
        if p not in xpts and p not in squad:
            continue
        players[p] = {"name": e["web_name"], "position": POS[e["element_type"]], "team": e["team"],
                      "price": e["now_cost"],
                      "xpts": {t: xpts.get(p, {}).get(t, 0.0) * availability(e, i) for i, t in enumerate(gws)}}
    return players
