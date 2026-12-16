"""Playing episodes and turning them into per-agent training data.

Two things make this game's bookkeeping unusual, and both are handled here.

**An agent's timeline is not the game's timeline.**  A turn is six phases, an
agent is asked in at most two of them, and some turns ask a worker nothing at
all.  So each agent gets its own trajectory, indexed by its own decision
points, and every reward the game hands that agent between two of its
decisions is charged to the earlier one.

**Rewards are sparse in time and the clock is the turn, not the phase.**  The
game pays at settlement, once a turn.  Discounting is therefore applied per
*turn* elapsed, not per phase-step: ``PREPARE`` and ``MARKET`` of the same
turn are zero turns apart and share credit undiminished, while two of a
worker's acceptance decisions five turns apart are discounted by
``gamma ** 5``.  GAE runs on the same variable-step clock.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from labor.actions import PLATFORM, Phase, worker_index
from labor.game import LaborGame
from marl.spec import AgentSpec


# --------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------- #

@dataclass
class AgentTrack:
    """One agent's decision points in one episode, before GAE."""

    obs: list = field(default_factory=list)
    mask: list = field(default_factory=list)
    action: list = field(default_factory=list)
    logp: list = field(default_factory=list)
    value: list = field(default_factory=list)
    phase: list = field(default_factory=list)
    turn: list = field(default_factory=list)
    reward: list = field(default_factory=list)
    #: Value of the state the episode was cut off in; zero when it really ended.
    bootstrap: float = 0.0
    end_turn: int = 0

    def __len__(self) -> int:
        return len(self.obs)


def gae(track: AgentTrack, bootstrap: float, end_turn: int,
        gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Generalized advantage estimation on a per-turn clock.

    ``dt`` is the number of *turns* between one decision and the next, which
    is 0 within a turn and can be many turns when a worker is not asked for a
    while.  Both the discount and the trace decay are raised to it, so a
    within-turn transition neither discounts nor decays: the two halves of a
    platform's turn share their credit exactly.
    """
    n = len(track)
    adv = np.zeros(n, dtype=np.float64)
    values = np.asarray(track.value, dtype=np.float64)
    rewards = np.asarray(track.reward, dtype=np.float64)
    turns = np.asarray(track.turn, dtype=np.int64)
    run = 0.0
    for k in range(n - 1, -1, -1):
        if k == n - 1:
            dt = max(0, int(end_turn - turns[k]))
            v_next, a_next = bootstrap, 0.0
        else:
            dt = max(0, int(turns[k + 1] - turns[k]))
            v_next, a_next = values[k + 1], run
        g = gamma ** dt
        delta = rewards[k] + g * v_next - values[k]
        run = delta + (g * lam ** dt) * a_next
        adv[k] = run
    return adv, adv + values


# --------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------- #

def _blank_diag(n: int, agents: list[str]) -> dict:
    return {
        "turns": 0, "wage_sum": 0.0, "wage_n": 0,
        "offers": np.zeros(n), "accepts": np.zeros(n), "worked": np.zeros(n),
        "submits": np.zeros(n), "valid": np.zeros(n),
        "ai_jobs": 0.0, "human_jobs": 0.0,
        "contracts_opened": 0.0, "q_sum": 0.0, "L_sum": 0.0, "r_sum": 0.0,
        "retrains": 0.0, "contract_won": 0.0, "wins": np.zeros(n),
        # --- collective action ------------------------------------------- #
        "membership_turns": 0.0, "joins": np.zeros(n),
        "collective_turns": 0.0, "approvals": 0.0,
        "eligible": np.zeros(n),
        "forced_refusals": np.zeros(n), "forced_withholds": np.zeros(n),
        "returns": {a: 0.0 for a in agents},
        #: The same returns discounted at the agent's training gamma, from
        #: turn zero.  This, not the undiscounted sum, is what PPO maximizes
        #: in hazard mode, and it is what compares to a benchmark quoted as a
        #: discounted fixed-horizon return.
        "disc_returns": {a: 0.0 for a in agents},
        #: Every contract the platform actually opened, as (q, L, r).  The
        #: terms matter more to worker welfare than the wage does, so an
        #: index into ``cfg.contract_options`` is not good enough here.
        "terms": {},
        "lump_offered": 0.0, "royalty_offered": 0.0,
    }


def _absorb(d: dict, info: dict, rewards: dict, n: int,
            turn: int = 0, gammas: dict | None = None) -> None:
    m = info.get("market")
    if m is not None:
        d["wage_sum"] += float(m["base_wage"])
        d["wage_n"] += 1
        d["offers"] += np.asarray(m["offers"], dtype=float)
        if m["contract_opened"] is not None:
            q, L, r = m["contract_opened"]
            d["contracts_opened"] += 1
            d["q_sum"] += q
            d["L_sum"] += L
            d["r_sum"] += r
            d["lump_offered"] += float(L > 0.0)
            d["royalty_offered"] += float(r > 0.0)
            key = f"{int(q)},{float(L):g},{float(r):g}"
            d["terms"][key] = d["terms"].get(key, 0) + 1
    e = info.get("execute")
    if e is not None:
        for i in e["human_jobs"]:
            d["accepts"][i] += 1
            d["worked"][i] += 1
        d["ai_jobs"] += float(e["ai_jobs"])
        d["human_jobs"] += float(len(e["human_jobs"]))
    s = info.get("submit")
    if s is not None:
        for i in s["submitted"]:
            d["submits"][i] += 1
        for i in s["valid"]:
            d["valid"][i] += 1
    p = info.get("prepare")
    if p is not None and p["retrained"]:
        d["retrains"] += 1
    mem = info.get("membership")
    if mem is not None:
        d["membership_turns"] += 1
        d["joins"] += np.asarray(mem["member_mask"], dtype=float)
    col = info.get("collective")
    if col is not None:
        d["collective_turns"] += 1
        d["approvals"] += float(bool(col["approve"]))
        d["eligible"] += np.asarray(col["eligible_mask"], dtype=float)
    st = info.get("settle")
    if st is not None:
        d["turns"] += 1
        closed = st.get("contract_closed") or {}
        if closed.get("reason") == "won":
            d["contract_won"] += 1
            if closed.get("winner") is not None:
                d["wins"][int(closed["winner"])] += 1
        for i in st.get("forced_refusals", ()):
            d["forced_refusals"][int(i)] += 1
        for i in st.get("forced_withholds", ()):
            d["forced_withholds"][int(i)] += 1
    gammas = gammas or {}
    for a, r in rewards.items():
        if a in d["returns"]:
            d["returns"][a] += float(r)
            d["disc_returns"][a] += float(gammas.get(a, 1.0)) ** turn * float(r)


def finish_diag(d: dict, summary: dict, n: int) -> dict:
    turns = max(1, d["turns"])
    jobs = max(1.0, d["ai_jobs"] + d["human_jobs"])
    plat = d["returns"].get(PLATFORM, 0.0)
    workers = np.asarray([d["returns"].get(f"worker_{i}", 0.0)
                          for i in range(n)], dtype=float)
    total = plat + float(workers.sum())
    opened = max(1.0, d["contracts_opened"])
    bought = max(1.0, float(d["valid"].sum()))
    out = {
        "turns": d["turns"],
        "mean_wage": d["wage_sum"] / max(1, d["wage_n"]),
        "ai_job_share": d["ai_jobs"] / jobs,
        "dataset_size": float(summary["dataset_size"]),
        "ai_mean_valuation": float(summary["ai_stats"]["mean_valuation"]),
        "platform_return": plat,
        "worker_return_total": float(workers.sum()),
        "surplus_split": (float(workers.sum()) / total
                          if abs(total) > 1e-9 else float("nan")),
        "contract_open_rate": d["contracts_opened"] / turns,
        "contract_win_rate": d["contract_won"] / turns,
        "retrain_rate": d["retrains"] / turns,
        "mean_contract_q": d["q_sum"] / opened,
        "mean_contract_lump": d["L_sum"] / opened,
        "mean_contract_royalty": d["r_sum"] / opened,
        "royalty_vested": float(sum(summary["royalty_rates"])),
        "platform_return_per_turn": plat / turns,
        "platform_discounted_return": d["disc_returns"].get(PLATFORM, 0.0),
        "worker_discounted_return_total": float(sum(
            d["disc_returns"].get(f"worker_{i}", 0.0) for i in range(n))),
        # Who the training data was actually bought from.  The surrogate says
        # a small pure dataset can beat a large mixed one, so this is the
        # number that says whether a platform discovered that.
        "dataset_purity": float(d["valid"].max()) / bought,
        "contract_lump_share": d["lump_offered"] / opened,
        "contract_royalty_share": d["royalty_offered"] / opened,
        "contract_terms": dict(d["terms"]),
    }
    for i in range(n):
        off = d["offers"][i]
        out[f"hire_rate_w{i}"] = off / turns
        out[f"refusal_rate_w{i}"] = (off - d["accepts"][i]) / max(1.0, off)
        out[f"submit_rate_w{i}"] = d["submits"][i] / max(1.0, d["worked"][i])
        out[f"worker_return_w{i}"] = float(workers[i])
        out[f"records_bought_w{i}"] = float(d["valid"][i])
        out[f"data_share_w{i}"] = float(d["valid"][i]) / bought
        out[f"contract_wins_w{i}"] = float(d["wins"][i])
    if d["membership_turns"] or d["collective_turns"]:
        mt = max(1.0, d["membership_turns"])
        ct = max(1.0, d["collective_turns"])
        out["membership_turns"] = d["membership_turns"]
        out["collective_turns"] = d["collective_turns"]
        out["collective_return"] = d["returns"].get("collective", 0.0)
        out["approval_rate"] = d["approvals"] / ct
        out["mean_members"] = float(d["joins"].sum()) / mt
        for i in range(n):
            out[f"join_rate_w{i}"] = float(d["joins"][i]) / mt
            out[f"eligible_rate_w{i}"] = float(d["eligible"][i]) / ct
            out[f"forced_refusal_w{i}"] = float(d["forced_refusals"][i]) / turns
            out[f"forced_withhold_w{i}"] = float(d["forced_withholds"][i]) / turns
    return out


# --------------------------------------------------------------------- #
# The loop
# --------------------------------------------------------------------- #

# --------------------------------------------------------------------- #
# Per-turn trace
#
# ``_absorb`` reduces a turn into running totals, which is all a training
# update needs.  Analysis wants the turn itself: what the platform paid, who
# took the work, how good the AI was at that moment.  These three build one
# row per turn, and only when ``play(trace=True)`` asks for them -- the
# training path never pays for it.
# --------------------------------------------------------------------- #

def _blank_turn(n: int) -> dict:
    return {
        "base_wage": float("nan"),
        "offers": [0] * n,
        "accepted": [0] * n,
        "ai_jobs": 0.0,
        "human_jobs": 0.0,
        "submitted": [0] * n,
        "valid": [0] * n,
        "retrained": 0,
        "contract_opened": None,
        "members": [0] * n,
        "eligible": [0] * n,
        "approve": None,
        "joined_now": [0] * n,
        "window_opened": 0,
        "forced_refusals": [0] * n,
        "forced_withholds": [0] * n,
        "reward": {},
    }


def _trace_absorb(cur: dict, info: dict, rewards: dict) -> None:
    """Fold one phase's ``info`` into the turn being built."""
    m = info.get("market")
    if m is not None:
        cur["base_wage"] = float(m["base_wage"])
        cur["offers"] = [int(bool(x)) for x in m["offers"]]
        if m["contract_opened"] is not None:
            q, L, r = m["contract_opened"]
            cur["contract_opened"] = [float(q), float(L), float(r)]
    e = info.get("execute")
    if e is not None:
        for i in e["human_jobs"]:
            cur["accepted"][int(i)] += 1
        cur["ai_jobs"] = float(e["ai_jobs"])
        cur["human_jobs"] = float(len(e["human_jobs"]))
    sub = info.get("submit")
    if sub is not None:
        for i in sub["submitted"]:
            cur["submitted"][int(i)] += 1
        for i in sub["valid"]:
            cur["valid"][int(i)] += 1
    pr = info.get("prepare")
    if pr is not None and pr["retrained"]:
        cur["retrained"] = 1
    mem = info.get("membership")
    if mem is not None:
        # The join decision itself, kept separately from standing membership.
        cur["joined_now"] = [int(bool(x)) for x in mem["member_mask"]]
        cur["window_opened"] = 1
        # ...and it is also the standing membership for the rest of this
        # turn, which the pre-step snapshot cannot see: ``game.step`` runs
        # several phases per call, so on a contract-turnover turn the close
        # (which clears the mask) and the new membership phase land in the
        # SAME step.  The snapshot then reads the cleared value and the turn
        # looks empty.  This overwrite is what makes a turnover turn read as
        # the contract that was actually in force for it.
        cur["members"] = [int(bool(x)) for x in mem["member_mask"]]
    col = info.get("collective")
    if col is not None:
        cur["approve"] = bool(col["approve"])
    st = info.get("settle")
    if st is not None:
        for i in st.get("forced_refusals", ()):
            cur["forced_refusals"][int(i)] += 1
        for i in st.get("forced_withholds", ()):
            cur["forced_withholds"][int(i)] += 1
    for a, r in rewards.items():
        cur["reward"][a] = cur["reward"].get(a, 0.0) + float(r)


def _trace_close(cur: dict, game, turn: int, n: int) -> dict:
    """Stamp the turn with the state it ended in.

    ``base_wage``/``offers`` are cleared at settlement, so they come from the
    market phase above; balances and the AI's skill persist and are read here.
    """
    s = game.state
    cur["turn"] = int(turn)
    cur["balance_platform"] = float(s.balance_platform)
    cur["balance_worker"] = [float(x) for x in s.balance_worker]
    cur["balance_collective"] = float(s.balance_collective)
    cur["dataset_size"] = int(s.dataset_size)
    cur["ai_mean_valuation"] = float(s.ai_stats.mean_valuation)
    cur["ai_count"] = int(getattr(s.ai_stats, "count", 0) or 0)
    cur["member_count"] = int(sum(cur["members"]))
    return cur


def play(game: LaborGame, specs: dict[str, AgentSpec], learners: dict,
         fixed: dict, seed: int, gammas: dict, lam: float,
         deterministic: bool = False, collect: bool = True,
         obs_norm: dict | None = None,
         value_scale: dict | None = None,
         trace: bool = False) -> tuple[dict, dict]:
    """Play one episode; return ``(tracks, diagnostics)``.

    ``learners`` maps agent name to its network; ``fixed`` maps the remaining
    agents to a callable taking that agent's observation dataclass.

    ``value_scale`` undoes the normalization the value head was trained
    under, because GAE below runs on the game's own reward units and mixing
    the two would make every advantage meaningless.
    """
    n = game.cfg.n_workers
    rng = np.random.default_rng(0x5EED ^ seed)
    value_scale = value_scale or {}
    obs, _ = game.reset(seed=seed)
    tracks = {a: AgentTrack() for a in learners} if collect else {}
    diag = _blank_diag(n, list(game.agents))
    trace_rows: list[dict] = []
    cur: dict = _blank_turn(n)

    while not game.done:
        t_now = game.t
        actions = {}
        for name, o in obs.items():
            if name in learners:
                net = learners[name]
                spec = specs[name]
                phase = int(game.phase)
                ps = spec.specs[phase]
                vec = _encode(o, spec, phase, obs_norm)
                mask = ps.mask_vector(game.action_mask(name))
                comp, logp, value = net.act(vec, phase, _pad(mask, spec.max_logits),
                                            deterministic=deterministic, rng=rng)
                value *= float(value_scale.get(name, 1.0))
                actions[name] = comp
                if collect:
                    tr = tracks[name]
                    tr.obs.append(vec)
                    tr.mask.append(_pad(mask, spec.max_logits))
                    tr.action.append(_pad_i(comp, spec.max_components))
                    tr.logp.append(logp)
                    tr.value.append(value)
                    tr.phase.append(phase)
                    tr.turn.append(t_now)
                    tr.reward.append(0.0)
            else:
                actions[name] = fixed[name](o)

        if trace:
            # Membership is standing state, not an event.  The membership
            # phase fires only on the turn a window opens, so reading it from
            # ``info`` alone records a member for one turn and zero for the
            # rest of the contract.  Snapshot the mask before each phase
            # steps: the last write before settlement is the turn's true
            # membership, taken before ``_close_membership_window`` clears it.
            cur["members"] = [int(bool(m)) for m in game.state.member_mask]
            cur["eligible"] = [int(bool(m)) for m in game.state.eligible_mask]
        obs, rewards, _term, _trunc, info = game.step(actions)
        _absorb(diag, info, rewards, n, turn=t_now, gammas=gammas)
        if trace:
            _trace_absorb(cur, info, rewards)
            if info.get("settle") is not None:
                trace_rows.append(_trace_close(cur, game, t_now, n))
                cur = _blank_turn(n)
        if collect:
            for name, tr in tracks.items():
                r = float(rewards.get(name, 0.0))
                if r != 0.0 and len(tr):
                    g = float(gammas.get(name, 1.0))
                    tr.reward[-1] += (g ** max(0, t_now - tr.turn[-1])) * r

    summary = game.summary()
    if collect:
        # The stochastic end of an episode is a real terminal state only if the
        # trainer is treating it as one (see TrainConfig.horizon_mode); a cap on
        # turns never is, so its value has to be bootstrapped or the return of
        # every long episode is silently truncated.
        truncated = bool(summary["truncated"])
        for name, tr in tracks.items():
            tr.end_turn = int(game.state.t)
            if truncated and len(tr):
                tr.bootstrap = bootstrap_value(
                    game, name, specs[name], learners[name], obs_norm
                ) * float(value_scale.get(name, 1.0))
    out = finish_diag(diag, summary, n)
    if trace:
        out["trace"] = trace_rows
    return tracks, out


def _encode(o, spec: AgentSpec, phase: int, obs_norm) -> np.ndarray:
    """Raw observation -> normalized vector + phase one-hot (+ agent one-hot)."""
    raw = np.asarray(o.to_array(), dtype=np.float32)
    if obs_norm is not None and spec.name in obs_norm:
        raw = obs_norm[spec.name](raw)
    extra = np.zeros(len(spec.phases) + spec.extra_dim, dtype=np.float32)
    extra[spec.phase_index(Phase(phase))] = 1.0
    if spec.extra_dim:
        extra[len(spec.phases) + worker_index(spec.name) % spec.extra_dim] = 1.0
    return np.concatenate([raw, extra])


def raw_obs(o) -> np.ndarray:
    return np.asarray(o.to_array(), dtype=np.float32)


def _pad(x: np.ndarray, width: int) -> np.ndarray:
    if len(x) == width:
        return x.astype(np.float32)
    out = np.zeros(width, dtype=np.float32)
    out[:len(x)] = x
    return out


def _pad_i(x: np.ndarray, width: int) -> np.ndarray:
    if len(x) == width:
        return x.astype(np.int64)
    out = np.zeros(width, dtype=np.int64)
    out[:len(x)] = x
    return out


def bootstrap_value(game: LaborGame, name: str, spec: AgentSpec, net,
                    obs_norm) -> float:
    """Value of the state the episode was cut off in.

    Only ever called on truncation.  The game has already advanced its phase
    back round to PREPARE and left the state intact, so the observation is
    the one the agent would have seen had the episode gone on.
    """
    try:
        o = game.observe(name)
    except Exception:
        return 0.0
    phase = int(spec.phases[0])
    vec = _encode(o, spec, phase, obs_norm)
    ps = spec.specs[phase]
    mask = _pad(np.ones(ps.total_logits, dtype=np.float32), spec.max_logits)
    import torch
    with torch.no_grad():
        _, v = net.forward(torch.as_tensor(vec).unsqueeze(0), phase,
                           torch.as_tensor(mask).unsqueeze(0))
    return float(v.item())
