"""BLS data helpers and environment. No globals: pass bundle/df explicitly."""
import pyarrow as pa
import pyarrow.compute as pc
from brain_drain.processing.bls import compute_score, decode_moves
import matplotlib.pyplot as plt

def query_to_df(query):
    """Load a BrainDrain query. Returns (bundle, df)."""
    bundle = query.load()
    sol = bundle.solutions.select(["taskId", "playerId", "score", "gaps_used", "skip"]).to_pandas()
    task = (bundle.tasks.select(["id", "difficulty", "par_score", "par_moves"]).to_pandas()
            .rename(columns={"id": "taskId"}))
    task["taskId"] = task["taskId"].astype("int64")
    task["par_score"] = task["par_score"].astype("float64")
    df = sol.merge(task, on="taskId", how="left", validate="many_to_one")
    df["skip"] = df["skip"].fillna(False).astype(bool)
    print(df.shape)
    return bundle, df


def task_pairs(bundle, task_id):
    T = bundle.tasks
    t = T.filter(pc.equal(T["id"], pa.scalar(task_id, type=T["id"].type)))
    if t.num_rows != 1:
        raise ValueError(f"Expected 1 task for id {task_id}, found {t.num_rows}")
    return t["accepted_pairs"][0].as_py()


def player_moves(bundle, i):
    """Player i's moves as (op, col, pos) tuples."""
    S = bundle.solutions
    cols = ["moves_col_idx", "moves_row_idx", "moves_op_id", "moves_time_ms"]
    r = {c: S[c][i].as_py() for c in cols}
    if r["moves_op_id"] is None:
        raise ValueError(f"Row {i} has no action history.")
    moves = decode_moves(r["moves_col_idx"], r["moves_row_idx"],
                         r["moves_op_id"], r["moves_time_ms"])
    return [(m["op_id"], m["col_idx"], m["row_idx"]) for m in moves]


def eval_next_move(agent, bundle, df, rows, k=3):
    """At each step of each player's real game: is the player's move the agent's top pick?"""
    hits1 = hitsk = n = 0; nll = 0.0
    for i in rows:
        try: moves = player_moves(bundle, i)
        except Exception: continue
        env = BLSEnv(bundle, df, i)
        if hasattr(agent, "new_game"): agent.new_game(df.loc[i, "par_score"])
        for true_move in moves:
            probs = agent.policy(env)
            ranked = sorted(probs, key=probs.get, reverse=True)
            hits1 += ranked[0] == true_move
            hitsk += true_move in ranked[:k]
            nll += -np.log(max(probs.get(true_move, 0.0), 1e-12)); n += 1
            env.step(true_move)
            if hasattr(agent, "history"): agent.history.append(true_move)
    return {"top1": hits1 / n, f"top{k}": hitsk / n, "nll_per_move": nll / n, "n_moves": n}

class BLSEnv:
    """Move = (op, seq, pos); op 1 = insert gap, 0 = remove gap."""
    def __init__(self, bundle, df, i, bonus=1.15):
        self.i, self.bonus = i, bonus
        self.pairs = task_pairs(bundle, int(df.loc[i, "taskId"]))
        self.max_gaps = int(df.loc[i, "par_moves"])
        self.seqs = [list(a) for a in bundle.solutions["shuffled_assets"][i].as_py()]

    def copy(self):
        e = BLSEnv.__new__(BLSEnv)
        e.i, e.bonus, e.pairs, e.max_gaps = self.i, self.bonus, self.pairs, self.max_gaps
        e.seqs = [list(s) for s in self.seqs]
        return e

    def state(self):  return ["".join(s) for s in self.seqs]
    def gaps(self):   return sum("".join(s).rstrip("-").count("-") for s in self.seqs)
    def score(self):  return compute_score(self.state(), self.pairs, completeRowBonusMultiplier=self.bonus)

    def legal_moves(self):
        can_insert = self.gaps() < self.max_gaps
        moves = []
        for c, s in enumerate(self.seqs):
            if can_insert:
                moves += [(1, c, p) for p in range(len(s) + 1)]
            moves += [(0, c, p) for p, ch in enumerate(s) if ch == "-"]
        return moves

    def step(self, move):
        op, c, p = move
        if op == 1: self.seqs[c].insert(p, "-")
        elif self.seqs[c][p] == "-": del self.seqs[c][p]
        else: raise ValueError(f"illegal remove {move}")

import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance
from brain_drain.processing.bls import compute_score
from tools_and_environment import BLSEnv, player_moves


def recorded_solution(bundle, i):
    """The player's submitted alignment for row i."""
    return list(bundle.solutions["solution"][i].as_py())


def rollout(agent, bundle, df, i, max_steps=100):
    env = BLSEnv(bundle, df, i); moves = []
    for _ in range(max_steps):
        mv = agent.act(env)               # a move, or None to stop
        if mv is None: break
        env.step(mv); moves.append(mv)
    return env, moves


def seq_distance(a, b):
    """Mean per-sequence mismatch between two alignments (0 = identical)."""
    d = []
    for x, y in zip(a, b):
        x, y = x.rstrip("-"), y.rstrip("-"); w = max(len(x), len(y))
        d.append(sum(p != q for p, q in zip(x.ljust(w, "-"), y.ljust(w, "-"))) / max(w, 1))
    return float(np.mean(d))


def eval_rollouts(agent, bundle, df, rows, max_steps=100):
    rec, failed = [], 0
    for i in rows:
        if hasattr(agent, "new_game"): agent.new_game(df.loc[i, "par_score"])
        try:
            env, moves = rollout(agent, bundle, df, i, max_steps)
            pm = player_moves(bundle, i)
            recorded = recorded_solution(bundle, i)
        except Exception:
            failed += 1; continue
        rec.append({
            "row": i,
            "agent_score": env.score(),
            "player_score": compute_score(recorded, env.pairs, completeRowBonusMultiplier=env.bonus),
            "agent_gaps": env.gaps(), "player_gaps": int(df.loc[i, "gaps_used"]),
            "agent_n_moves": len(moves), "player_n_moves": len(pm),
            "solution_dist": seq_distance(env.state(), recorded),
        })
    if failed: print(f"skipped {failed} rows (no history or bad data)")
    r = pd.DataFrame(rec).set_index("row")
    summary = {f"W1_{m}": wasserstein_distance(r[f"agent_{m}"], r[f"player_{m}"])
               for m in ["score", "gaps", "n_moves"]}
    summary["mean_solution_dist"] = r["solution_dist"].mean()
    return r, summary


def agent_row(next_move, rollouts, summary):
    return {
        # next-move prediction (teacher forcing on players' real games)
        "top1 acc":          next_move["top1"],
        "top3 acc":          next_move["top3"],
        "NLL / move":        next_move["nll_per_move"],
        # full-game rollouts: outcomes
        "mean score":        rollouts["agent_score"].mean(),
        "mean gaps":         rollouts["agent_gaps"].mean(),
        "mean n_moves":      rollouts["agent_n_moves"].mean(),
        # distance to players (lower = more player-like)
        "W1 score":          summary["W1_score"],
        "W1 gaps":           summary["W1_gaps"],
        "W1 n_moves":        summary["W1_n_moves"],
        "solution dist":     summary["mean_solution_dist"],
    }

import numpy as np   # put this with the other imports at the top


def behavior_features(bundle, df, i, greedy=True):
    """Per-submission behavior features for row i, computed by replaying the player's moves in BLSEnv."""
    mv = player_moves(bundle, i)                     # [(op, col, pos), ...]
    n = len(mv)
    if n == 0:
        return {"n_moves": 0}

    env, sc, best = BLSEnv(bundle, df, i), [], 0
    sc.append(env.score())
    for m in mv:
        if greedy:   # slower: was this move the best available one?
            base, gains = sc[-1], {}
            for lm in env.legal_moves():
                e2 = env.copy(); e2.step(lm); gains[lm] = e2.score() - base
            if gains and gains.get(m, -np.inf) >= max(gains.values()) - 1e-9:
                best += 1
        env.step(m)
        sc.append(env.score())

    deltas = np.diff(sc)
    gain = sc[-1] - sc[0]
    reached = int(np.argmax(np.array(sc) - sc[0] >= 0.9 * gain)) if gain > 0 else n
    undo = sum(1 for a, b in zip(mv, mv[1:]) if a[1:] == b[1:] and a[0] != b[0])
    f = {
        "n_moves": n,
        "remove_share": sum(op == 0 for op, _, _ in mv) / n,
        "undo_rate": undo / max(n - 1, 1),
        "bad_move_share": float((deltas < 0).mean()),
        "t90": reached / n,
        "seq_jump": float(np.mean([a[1] != b[1] for a, b in zip(mv, mv[1:])])) if n > 1 else 0.0,
    }
    if greedy:
        f["greedy_share"] = best / n
    return f

QUADRANTS = ["greedy_climber", "greedy_thinker", "explorer", "minimal_editor"]

def quadrant_classes(behavior_df, thresholds=None, plot=True):
    """Split by median greedy_share and revise score (undo_rate + bad_move_share).
    Pass thresholds computed on train data to apply them to test data."""
    greedy = behavior_df["greedy_share"]
    think = behavior_df["undo_rate"] + behavior_df["bad_move_share"]
    # This is meaningful because it captures both the tendency to 
    if thresholds is None:
        thresholds = {"greedy": float(greedy.median()), "think": float(think.median())}

    hg = greedy > thresholds["greedy"]
    ht = think > thresholds["think"]
    behavior_df["class_rule"] = np.select(
        [hg & ~ht, hg & ht, ~hg & ht, ~hg & ~ht], QUADRANTS, default="unclassified")

    if plot:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        for name in QUADRANTS:
            m = behavior_df["class_rule"] == name
            ax.scatter(greedy[m], think[m], s=6, alpha=0.4, label=f"{name} ({m.sum()})")
        ax.axvline(thresholds["greedy"], color="k", ls="--", lw=1)
        ax.axhline(thresholds["think"], color="k", ls="--", lw=1)
        ax.set(xlabel="greedy_share (more greedy →)",
               ylabel="think (more revising and bad moves →)",
               title="Behavior quadrants (median splits)")
        ax.legend(markerscale=3, fontsize=8, loc="best")
        plt.tight_layout(); plt.show()

    print(behavior_df["class_rule"].value_counts())
    return thresholds