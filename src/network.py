from dataclasses import dataclass

import networkx as nx
import numpy as np

from .configuration import Params


@dataclass
class Network:
    n: int
    source: np.ndarray
    destiny: np.ndarray
    edge_weight: np.ndarray
    node_community: np.ndarray

    @property
    def out_strength(self) -> np.ndarray:
        return np.bincount(self.source, weights=self.edge_weight, minlength=self.n)

    def to_networkx(self) -> nx.DiGraph:
        graph = nx.DiGraph()
        graph.add_nodes_from(range(self.n))
        graph.add_weighted_edges_from(zip(self.source.tolist(), self.destiny.tolist(), self.edge_weight.tolist()))
        return graph


def _powerlaw_propensity(rng, n, exponent, cap=50.0):
    u = rng.random(n)
    return np.minimum((1.0 - u) ** (-1.0 / (exponent - 1.0)), cap)


def generate_network(p: Params, rng: np.random.Generator) -> Network:
    n, k = p.n_nodes, p.n_communities
    node_community = (np.arange(n) * k) // n
    th_out = _powerlaw_propensity(rng, n, p.power_law_exp)
    th_in = _powerlaw_propensity(rng, n, p.power_law_exp)

    m = int(n * p.avg_degree * 1.25)  # slack to compensate for ties
    source = rng.choice(n, m, p=th_out / th_out.sum())
    internal = rng.random(m) < p.frac_internal_edges
    destiny = np.empty(m, dtype=int)
    for c in range(k):
        for want_internal in (True, False):
            sel = np.flatnonzero((node_community[source] == c) & (internal == want_internal))
            if sel.size == 0:
                continue
            pool = np.flatnonzero(node_community == c) if want_internal else np.flatnonzero(node_community != c)
            prob = th_in[pool] / th_in[pool].sum()
            destiny[sel] = rng.choice(pool, sel.size, p=prob)

    keep = source != destiny
    key = np.unique(source[keep] * n + destiny[keep]) # remove duplicate edges
    target_edges = int(n * p.avg_degree)  # make avg_degree the real mean degree
    if key.size > target_edges:
        key = np.sort(rng.choice(key, target_edges, replace=False))
    source, destiny = key // n, key % n

    # biggest strongly connected component
    graph = nx.DiGraph(zip(source.tolist(), destiny.tolist()))
    scc = np.array(sorted(max(nx.strongly_connected_components(graph), key=len)))
    mapping = -np.ones(n, dtype=int)
    mapping[scc] = np.arange(scc.size)
    ok = (mapping[source] >= 0) & (mapping[destiny] >= 0)
    source, destiny = mapping[source[ok]], mapping[destiny[ok]]

    edge_weight = np.clip(rng.beta(p.weight_a, p.weight_b, source.size), 1e-3, 1.0)
    return Network(n=scc.size, source=source, destiny=destiny, edge_weight=edge_weight, node_community=node_community[scc])


def modularity_of_communities(net: Network) -> float:
    """
    Modularity of true partition, for check the experimental factor
    """
    graph = net.to_networkx()
    parts = [set(np.flatnonzero(net.node_community == c).tolist()) for c in np.unique(net.node_community)]
    return nx.community.modularity(graph, parts, weight="weight")
