import numpy as np

from .configuration import Params
from .moderation import select_targets
from .network import Network


class Simulation:
    S, B, V, M = 0, 1, 2, 3

    def __init__(self, network: Network, params: Params, rng: np.random.Generator):
        self.network, self.params, self.rng = network, params, rng
        n = network.n
        self.t = 0
        self.state = np.zeros(n, dtype=np.int8)
        self.x = rng.uniform(-1.0, 1.0, n)
        self.ever_B = np.zeros(n, dtype=bool)

        pool = np.flatnonzero(network.node_community == rng.choice(np.unique(network.node_community)))
        n_seeds = max(1, round(params.initial_node_frac * n))
        seeds = rng.choice(pool, min(n_seeds, pool.size), replace=False)
        self.state[seeds] = self.B
        self.x[seeds] += params.misinformation_displacement * (params.susceptibility - self.x[seeds])
        self.ever_B[seeds] = True

        self.B_hist = [self.state == self.B]
        self.counts = [self._count()]

    def _count(self):
        return np.bincount(self.state, minlength=4)

    @property
    def n_removed(self) -> int:
        return int((self.state == self.M).sum())

    def _opinion_step(self):
        """
        Each node listens to a randomly selected incoming neighbor ∝ w_ij
        """
        network, params = self.network, self.params
        alive = self.state != self.M
        idx = np.flatnonzero(alive[network.source] & alive[network.destiny])
        if idx.size == 0:
            return

        key = self.rng.exponential(size=idx.size) / network.edge_weight[idx]
        minkey = np.full(network.n, np.inf)
        np.minimum.at(minkey, network.destiny[idx], key)
        chosen = idx[key == minkey[network.destiny[idx]]]
        i, j, w = network.source[chosen], network.destiny[chosen], network.edge_weight[chosen]
        diff = self.x[i] - self.x[j]
        ok = np.abs(diff) < params.confidence_threshold
        self.x[j[ok]] += params.converge_intensity * w[ok] * diff[ok]

    def _contagion_step(self):
        """
        B -> S with prob. beta*w_ij*a(x_j); 
        B -> V with prob. gamma.
        """
        network, params = self.network, self.params
        b_old = self.state == self.B
        s_mask = self.state == self.S

        a = np.clip(1.0 - np.abs(self.x - params.susceptibility) / 2.0, 0.0, 1.0)
        idx = np.flatnonzero(b_old[network.source] & s_mask[network.destiny])
        new_b = np.zeros(network.n, dtype=bool)
        if idx.size:
            pij = np.clip(params.base_sharing_prob * network.edge_weight[idx] * a[network.destiny[idx]], 0.0, 0.999999)
            log_surv = np.bincount(network.destiny[idx], weights=np.log1p(-pij), minlength=network.n)
            new_b = s_mask & (self.rng.random(network.n) < 1.0 - np.exp(log_surv))

        verify = b_old & (self.rng.random(network.n) < params.verification_by_step_prob)
        self.state[verify] = self.V
        self.state[new_b] = self.B
        self.x[new_b] += params.misinformation_displacement * (params.susceptibility - self.x[new_b])
        self.ever_B |= new_b

    def step(self):
        self.t += 1
        self._opinion_step()
        self._contagion_step()
        targets = select_targets(self)
        self.state[targets] = self.M
        self.B_hist.append(self.state == self.B)
        self.counts.append(self._count())

    def run(self):
        for _ in range(self.params.t):
            self.step()
        return self
