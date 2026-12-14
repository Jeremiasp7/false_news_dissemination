import itertools
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from .configuration import LEVELS, Params
from .metrics import summarize
from .model import Simulation
from .network import generate_network


def run_one(params: Params) -> dict:
    rng = np.random.default_rng(params.seed)
    network = generate_network(params, rng)
    sim = Simulation(network, params, rng).run()
    row = summarize(sim)
    row.update({k: v for k, v in asdict(params).items() if k in LEVELS or k == "seed"})
    return row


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
