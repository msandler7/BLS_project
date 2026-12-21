import numpy as np

class RandomAgent:
    # Completely random agent that takes a random legal action with probability 1-p_stop, and otherwise does nothing.
    def __init__(self, p_stop=0.05, seed=42): self.p, self.rng = p_stop, np.random.default_rng(seed)
    def policy(self, env):
        L = env.legal_moves() 
        return {m: 1 / len(L) for m in L}
    def act(self, env):
        L = env.legal_moves()
        return None if (not L or self.rng.random() < self.p) else L[self.rng.integers(len(L))]