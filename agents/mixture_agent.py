"""mixture_agent.py: Bayesian mixture of expert agents (e.g. one BC expert per strategy type)."""
import numpy as np

STOP = None   # same STOP convention as BCAgent: None means "stop the game"


class MixtureAgent:
    """Plays a weighted average of several experts' policies.

    The weight of each expert is its posterior probability of being "the right one" for this
    player: it starts at the prior and, after every observed move, is multiplied by the
    probability that expert gave to that move (Bayes' rule). Experts that predict the
    player's moves well gain weight as the game goes on.
    """

    def __init__(self, agents, prior=None, adapt=True, greedy=False, seed=0):
        # Evnetually I want a prior to be equal to characterization of a players games so far 
        # I need trained experts already 
        self.names = list(agents)                         # e.g. ["greedy_climber", ...]
        self.agents = [agents[n] for n in self.names]
        # uniform prior by default
        p = np.ones(len(self.agents)) if prior is None else np.array([prior[n] for n in self.names], float)
        self.log_prior = np.log(p / p.sum())             # work in log space to avoid underflow
        self.adapt, self.greedy = adapt, greedy
        self.rng = np.random.default_rng(seed)
        self.new_game()

  
    def new_game(self, par_score=1.0):
        self.history = []                                # moves played so far (shared with experts)
        self.logw = self.log_prior.copy()                # current log-weights = prior
        self._seen, self._last = 0, None                 # moves already used, experts' last policies
        for a in self.agents:
            a.new_game(par_score)
            a.history = self.history                     # experts see the same move list

    # ---------- Bayesian weight update ----------
    def _update(self):
        """Fold any new move into the weights: logw += log P_expert(move)."""
        if self.adapt and self._last is not None and len(self.history) > self._seen:
            mv = self.history[-1]
            self.logw += np.log([max(d.get(mv, 0.0), 1e-12) for d in self._last])
        self._seen = len(self.history)

    def weights(self):
        # Probabilities (posteriors over experts)
        self._update()
        w = np.exp(self.logw - self.logw.max())
        return dict(zip(self.names, w / w.sum()))

    # ---------- playing ----------
    def policy(self, env):
        # Essentially blending the probability fo each expert
        self._update()
        dists = [a.policy(env) for a in self.agents]     
        self._last = dists
        w = np.exp(self.logw - self.logw.max()); w /= w.sum()
        actions = dists[0].keys()
        return {m: float(sum(wk * d.get(m, 0.0) for wk, d in zip(w, dists))) for m in actions}

    def act(self, env):
        pol = self.policy(env)
        acts, probs = list(pol), np.array(list(pol.values()))
        m = acts[int(np.argmax(probs))] if self.greedy else acts[self.rng.choice(len(acts), p=probs / probs.sum())]
        if m is not STOP:
            self.history.append(m)
        return m