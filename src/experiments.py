import itertools
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from .configuration import LEVELS, SCENARIO_REPS, SCENARIO_SEED_FRACTIONS, SCENARIO_STRATEGIES, Params
from .metrics import summarize
from .model import Simulation
from .network import generate_network


RECORDED = set(LEVELS) | {"seed", "mod_strategy", "initial_node_frac"}


def run_one(params: Params, keep_series: bool = False) -> dict:
    rng = np.random.default_rng(params.seed)
    network = generate_network(params, rng)
    sim = Simulation(network, params, rng).run()
    row = summarize(sim)
    row.update({k: v for k, v in asdict(params).items() if k in RECORDED})
    if keep_series:
        row["_counts"] = np.array(sim.counts)  # (t + 1, 4): S, B, V, M per step
        row["_opinions"] = sim.x[sim.state != sim.M].copy()  # final opinions of the nodes still on the platform
    return row


def _run_one_with_series(params: Params) -> dict:
    return run_one(params, keep_series=True)


def build_scenario_strategies(params: Params, reps: int = SCENARIO_REPS, base_seed: int = 1000):
    """Scenario 1: base configuration x the four moderation strategies."""
    return build_grid(params, {"mod_strategy": list(SCENARIO_STRATEGIES)}, reps=reps, base_seed=base_seed)


def build_scenario_seeds(params: Params, reps: int = SCENARIO_REPS, base_seed: int = 1000):
    """Scenario 2: size of the initial set of believers (B) x the four moderation strategies."""
    levels = {"initial_node_frac": list(SCENARIO_SEED_FRACTIONS), "mod_strategy": list(SCENARIO_STRATEGIES)}
    return build_grid(params, levels, reps=reps, base_seed=base_seed)


def run_scenario(grid: list, workers: int = 4):
    """Runs a scenario; returns (summary, time series in long format, final opinions in long format)."""
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_run_one_with_series, grid, chunksize=4))
    series, opinions = [], []
    for row in rows:
        counts = row.pop("_counts")
        opinions.append(pd.DataFrame({"mod_strategy": row["mod_strategy"], "initial_node_frac": row["initial_node_frac"],
                                      "seed": row["seed"], "opinion": row.pop("_opinions")}))
        for t, (s_, b_, v_, m_) in enumerate(counts):
            series.append({"mod_strategy": row["mod_strategy"], "initial_node_frac": row["initial_node_frac"],
                           "seed": row["seed"], "t": t, "S": s_, "B": b_, "V": v_, "M": m_,
                           "n_nodes": row["n_nodes"]})
    return pd.DataFrame(rows), pd.DataFrame(series), pd.concat(opinions, ignore_index=True)


def build_grid(params: Params, levels: dict = LEVELS, reps: int = 30, base_seed: int = 1000):
    """
    Same seed for replication across configurations
    """
    keys = list(levels)
    grid = []
    for combo in itertools.product(*(levels[k] for k in keys)):
        cfg = dict(zip(keys, combo))
        for r in range(reps):
            grid.append(replace(params, seed=base_seed + r, **cfg))
    return grid


def run_grid(grid: list, workers: int = 4) -> pd.DataFrame:
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(run_one, grid, chunksize=8))
    return pd.DataFrame(rows)
