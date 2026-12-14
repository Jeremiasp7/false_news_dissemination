import numpy as np

from .configuration import Params

STRATEGIES = ("none", "random", "high_degree", "reactive")


def select_targets(sim) -> np.ndarray:
    p: Params = sim.params
    empty = np.array([], dtype=int)
    if p.mod_strategy == "none" or sim.t < p.mod_delay:
        return empty

    budget = min(p.removed_nodes, int(p.max_removed_frac * sim.network.n) - sim.n_removed)
    if budget <= 0:
        return empty

    alive = np.flatnonzero(sim.state != sim.M)

    if p.mod_strategy == "random":
        cand = alive
        return sim.rng.choice(cand, min(budget, cand.size), replace=False)

    if p.mod_strategy == "high_degree":
        order = alive[np.argsort(-sim.network.out_strength[alive])]
        return order[:budget]

    if p.mod_strategy == "reactive":
        # nodes that were in B τ steps away and still at B
        cand = np.flatnonzero(sim.B_hist[sim.t - p.mod_delay] & (sim.state == sim.B))
        if cand.size == 0:
            return empty
        return sim.rng.choice(cand, min(budget, cand.size), replace=False)

    raise ValueError(f"estratégia desconhecida: {p.mod_strategy}")
