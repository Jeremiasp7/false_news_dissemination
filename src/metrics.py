import numpy as np

from .model import Simulation


def bimodality_coefficient(x: np.ndarray) -> float:
    """
    > 0.555 suggests a bimodal distribution.
    """
    m, s = x.mean(), x.std()
    if s == 0:
        return 0.0
    z = (x - m) / s
    skew, kurt = (z**3).mean(), (z**4).mean() - 3.0
    return float((skew**2 + 1.0) / (kurt + 3.0))


def esteban_ray(x: np.ndarray, bins: int = 10, alpha: float = 1.6) -> float:
    hist, edges = np.histogram(x, bins=bins, range=(-1, 1))
    pi = hist / hist.sum()
    y = 0.5 * (edges[:-1] + edges[1:])
    dist = np.abs(y[:, None] - y[None, :])
    return float(np.sum((pi[:, None] ** (1 + alpha)) * pi[None, :] * dist))


def summarize(sim: Simulation) -> dict:
    n = sim.network.n
    b_series = np.array([c[Simulation.B] for c in sim.counts]) / n
    alive = sim.state != Simulation.M
    x, node_community = sim.x[alive], sim.network.node_community[alive]

    total_var = x.var()
    between = sum((node_community == c).sum() * (x[node_community == c].mean() - x.mean()) ** 2
                  for c in np.unique(node_community)) / x.size if x.size else 0.0

    return {
        "n_nodes": n,
        "peak_B": b_series.max(),
        "t_peak": int(b_series.argmax()),
        "final_reach": sim.ever_B.mean(),
        "removed_frac": sim.n_removed / n,
        "opinion_var": total_var,
        "bimodality": bimodality_coefficient(x),
        "esteban_ray": esteban_ray(x),
        "opinion_between_comm": between / total_var if total_var > 0 else 0.0,
    }
