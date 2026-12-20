from brain_drain.processing.bls import compute_score
from brain_drain.processing.bls import decode_moves


def task_pairs(bundle, task_id):
    T = bundle.tasks
    t = T.filter(pc.equal(T["id"], pa.scalar(task_id, type=T["id"].type)))
    if t.num_rows != 1:
        raise ValueError(f"Expected 1 task for id {task_id}, found {t.num_rows}")
    return t["accepted_pairs"][0].as_py()



class BLSEnv:
    def __init__(self, bundle, task_pairs, i):
        S = bundle.solutions
        self.i = i
        self.pairs = task_pairs(int(df.loc[i, "taskId"]))
        self.max_gaps = int(df.loc[i, "par_moves"])
        self.seqs = [list(a) for a in S["shuffled_assets"][i].as_py()]
    def state(self):  return [''.join(s) for s in self.seqs]
    def gaps(self):   return sum(''.join(s).rstrip("-").count("-") for s in self.seqs)
    def score(self):  return compute_score(self.state(), self.pairs, completeRowBonusMultiplier=1.15)
    def legal_moves(self):
        moves = []
        for c, s in enumerate(self.seqs):
            if self.gaps() < self.max_gaps:
                moves += [(1, c, p) for p in range(len(s) + 1)]
            moves += [(0, c, p) for p, ch in enumerate(s) if ch == "-"]
        return moves
    def step(self, move):
        op, c, p = move
        if op == 1: self.seqs[c].insert(p, "-")
        elif self.seqs[c][p] == "-": del self.seqs[c][p]
        else: raise ValueError(f"illegal remove {move}")

def player_moves(i):
    _, moves, _ = replay(i)
    return [(m["op_id"], m["col_idx"], m["row_idx"]) for m in moves]