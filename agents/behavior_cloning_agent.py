"""Behavior-cloning (BC) agent for BLS: a conditional logit over legal moves + STOP.

At every step the agent scores each candidate action (every legal move, plus a
STOP action) with a linear utility u = x . w and picks with probability
softmax(u). The weights w are fit by maximum likelihood on the moves players
actually made, with an L2 penalty.

Uses the plain BLSEnv from tools_and_environment.py. The agent remembers its own
moves for the "same_seq"/"undo" features, so call agent.new_game(par_score) before
each game.

Usage:
    from tools_and_environment import BLSEnv
    from bc_agent import BCAgent, build_examples

    EX = build_examples(bundle, df, train_rows)              # {row: [(X, chosen)]}
    agent = BCAgent(l2=1e-3).fit(EX)
    env = BLSEnv(bundle, df, i)
    agent.new_game(df.loc[i, "par_score"])
    while (m := agent.act(env)) is not None:
        env.step(m)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from tools_and_environment import BLSEnv, player_moves

FEAT_NAMES = ["d_score", "improves", "worsens", "is_insert", "is_remove", "same_seq", "undo",
              "pos_rel", "STOP", "STOP*gaps_left", "STOP*log_steps", "STOP*score_vs_par"]
STOP = None   # the STOP action


# ---------- features ----------

def score_after(env, move):
    """Score env would have after move, without changing env."""
    e = env.copy(); e.step(move)
    return e.score()


def candidates(env, hist, par_score):
    # Given an environment state, return (legal moves, feature matrix).

    # First I need to get the pareto_score of the game (required score to pass)
    par_score = float(par_score) if par_score else 1.0
    # Get the last move if one exists, and information about current state 
    last = hist[-1] if hist else None
    base = env.score()
    gaps_left = (env.max_gaps - env.gaps()) / max(env.max_gaps, 1)
    # Get the legal moves and their features
    legal, rows = env.legal_moves(), []

    #Collects all the legal moves and how their score would change if they would be played 
    for m in legal:
        op, c, p = m
        d = score_after(env, m) - base
        rows.append([d, d > 0, d < 0, op == 1, op == 0,
                     last is not None and c == last[1],                          # same_seq
                     last is not None and m[1:] == last[1:] and op != last[0],   # undo
                     p / max(len(env.seqs[c]), 1), 0, 0, 0, 0])

    # This is the option to stop (essentially submit the game)
    rows.append([0] * 8 + [1, gaps_left, np.log1p(len(hist)), base / par_score])
    return legal + [STOP], np.asarray(rows, dtype=float)


# ---------- training data ----------

def row_examples(bundle, df, i):
# This constructs one ". It replays one player's whole 
# game and returns a list of examples, one per decision (n moves + STOP). 
# Each example is the feature table of all legal options at that step plus the index of the one the player picked,
#  not just the features of the chosen move.
    env, out, hist = BLSEnv(bundle, df, i), [], []
    par = df.loc[i, "par_score"]
    for m in player_moves(bundle, i):
        legal, X = candidates(env, hist, par)
        out.append((X, legal.index(m)))   # ValueError if the player's move isn't legal here
        env.step(m); hist.append(m)
    legal, X = candidates(env, hist, par)
    out.append((X, legal.index(STOP)))
    return out


def build_examples(bundle, df, rows, verbose=False):
    # Build the training data set: I want the features of the legal moves at each step, and which move the player actually chose.
    # I also build the candidates right away for future purposes
    EX, failed = {}, 0
    for i in rows:
        try:
            EX[i] = row_examples(bundle, df, i)
        except Exception:
            failed += 1
    if verbose:
        print(f"built {len(EX)} rows, skipped {failed}")
    return EX


def flatten(EX):
    """{row: examples} -> one flat list of (X, chosen)."""
    return [e for ex in EX.values() for e in ex]


# ---------- agent ----------

class BCAgent:
    def __init__(self, l2=1e-3, seed=0, greedy=False):
        self.l2, self.rng, self.greedy = l2, np.random.default_rng(seed), greedy
        self.new_game()

    def new_game(self, par_score=1.0):
        """Call before each game: clears the agent's move memory and sets the puzzle's par score."""
        self.history, self.par_score = [], par_score

    @staticmethod
    def _stack(examples):
        """Stack per-step candidate matrices; return X, group sizes, group starts, chosen rows."""
        Xs = [X for X, _ in examples]
        sizes = np.array([len(X) for X in Xs])
        starts = np.r_[0, np.cumsum(sizes)[:-1]]
        X = np.vstack(Xs)
        chosen = starts + np.array([c for _, c in examples])
        return X, sizes, starts, chosen

    def fit(self, examples):
        # Here we are basically fitting to find the set of weights w 
        # That make a players play most probable 

        # Set up
        if isinstance(examples, dict):
            examples = flatten(examples)
        X, sizes, starts, chosen = self._stack(examples)
        n = len(examples)

        def f(w):
            u = X @ w
            mx = np.maximum.reduceat(u, starts)               # per-step max, for stability
            e = np.exp(u - np.repeat(mx, sizes))
            s = np.add.reduceat(e, starts)
            #is the average negative log-probability of the player's chosen option, which is the standard multinomial log-likelihood. 
            # It's lower when the agent gives more probability to what players actually did.
            nll = (-(u[chosen].sum()) + (mx + np.log(s)).sum()) / n + self.l2 * w @ w

            # This is getting the gradients (essential for minimization)
            p = e / np.repeat(s, sizes)
            g = (-(X[chosen].sum(0)) + (p[:, None] * X).sum(0)) / n + 2 * self.l2 * w
            return nll, g

        # This is  solving MLE with 
        res = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
        self.w, self.train_nll, self.converged = res.x, res.fun, res.success
        return self

    def avg_nll(self, examples):
        """Mean per-step NLL on held-out examples (no L2 term). Lower is better."""
        if isinstance(examples, dict):
            examples = flatten(examples)
        X, sizes, starts, chosen = self._stack(examples)
        u = X @ self.w
        mx = np.maximum.reduceat(u, starts)
        s = np.add.reduceat(np.exp(u - np.repeat(mx, sizes)), starts)
        return float(((mx + np.log(s)).sum() - u[chosen].sum()) / len(examples))

    def accuracy(self, examples):
        """Share of steps where the top-probability action is the one the player chose."""
        if isinstance(examples, dict):
            examples = flatten(examples)
        return float(np.mean([int(np.argmax(X @ self.w)) == c for X, c in examples]))

    def policy(self, env):
        # https://sidravi1.github.io/blog/2019/11/10/logit-choice-model 
        """{action: probability} over legal moves (None)."""
        # First I get legal set of moves and their features (X), given the current enviornment state 
        legal, X = candidates(env, self.history, self.par_score)
        # Then I compute the utility of each legal move, and convert it to a probability distribution using softmax
        u = X @ self.w
        p = np.exp(u - u.max())
        p /= p.sum()
        # Next I return a dict of each legal move and its probability of being chosen by the agent
        return dict(zip(legal, p))

    def act(self, env):
        """A move, or None for STOP."""

        # So basically the palyer than acts with probability proportional to the likelihood as calcuated by the policy
        pol = self.policy(env)
        if self.greedy:
            m = max(pol, key=pol.get)
        else:
            acts = list(pol)
            m = acts[self.rng.choice(len(acts), p=np.array(list(pol.values())))]
        if m is not STOP:
            self.history.append(m)
        return m

    def weights(self):
        return pd.Series(self.w, index=FEAT_NAMES).round(3)


# ---------- simulation ----------

def rollout(agent, env, max_steps=200):
    """Let the agent play env until STOP or max_steps. Returns (final score, moves)."""
    moves = []
    for _ in range(max_steps):
        m = agent.act(env)
        if m is STOP:
            break
        env.step(m)
        moves.append(m)
    return env.score(), moves
