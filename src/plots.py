"""Gráficos básicos."""
import matplotlib.pyplot as plt
import numpy as np

from .model import Simulation


_T95 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def _ci95(values) -> float:
    """
    Half-width of the 95% CI of the mean (Student t for small samples).
    """
    values = np.asarray(values, dtype=float)
    n = values.size
    if n < 2:
        return 0.0
    return _T95.get(n - 1, 1.96) * values.std(ddof=1) / np.sqrt(n)


def plot_scenario_strategies(df, series, path=None):
    """
    Scenario 1: mean B(t) per strategy, final reach and polarization (Esteban-Ray)
    """
    order = [s for s in ("none", "random", "high_degree", "reactive") if s in set(df["mod_strategy"])]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))

    series = series.assign(B_frac=series["B"] / series["n_nodes"])
    for strat in order:
        curve = series[series["mod_strategy"] == strat].groupby("t")["B_frac"].mean()
        ax[0].plot(curve.index, curve.values, label=strat)
    ax[0].set(xlabel="passo", ylabel="fração em B (média das réplicas)", title="Propagação ao longo do tempo")
    ax[0].legend()

    for axis, metric, title in ((ax[1], "final_reach", "Alcance final"), (ax[2], "esteban_ray", "Polarização (Esteban-Ray)")):
        means = [df[df["mod_strategy"] == s][metric].mean() for s in order]
        errs = [_ci95(df[df["mod_strategy"] == s][metric]) for s in order]
        axis.bar(order, means, yerr=errs, capsize=4, color=[f"C{i}" for i in range(len(order))])
        axis.set(ylabel=metric, title=title + " (IC 95%)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_scenario_seeds(df, path=None):
    """
    Scenario 2: metrics vs. initial fraction of believers, one line per strategy.
    """
    order = [s for s in ("none", "random", "high_degree", "reactive") if s in set(df["mod_strategy"])]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for axis, metric, title in ((ax[0], "final_reach", "Alcance final"), (ax[1], "peak_B", "Pico de B"),
                                (ax[2], "esteban_ray", "Polarização (Esteban-Ray)")):
        for strat in order:
            g = df[df["mod_strategy"] == strat].groupby("initial_node_frac")[metric]
            mean = g.mean()
            ci = g.apply(_ci95)
            axis.errorbar(mean.index * 100, mean.values, yerr=ci.values, marker="o", capsize=3, label=strat)
        axis.set(xscale="log", xlabel="B inicial (% dos nós)", ylabel=metric, title=title + " (IC 95%)")
    ax[0].legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_run(sim: Simulation, path=None):
    counts = np.array(sim.counts)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for idx, name in enumerate(["S", "B", "V", "M"]):
        ax[0].plot(counts[:, idx], label=name)
    ax[0].set(xlabel="passo", ylabel="nós", title="Estados ao longo do tempo")
    ax[0].legend()
    ax[1].hist(sim.x[sim.state != Simulation.M], bins=30, range=(-1, 1))
    ax[1].set(xlabel="opinião", ylabel="nós", title="Distribuição final de opiniões")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_states_opinions(series, opinions, by, path=None, where=None, title=None):
    """
    One column per value of `by` (e.g. "mod_strategy" or "initial_node_frac").
    Top row: mean fraction of nodes in S, B, V, M over time (average of the replicates).
    Bottom row: histogram of the final opinions (replicates pooled together).
    `where` filters both tables, e.g. {"mod_strategy": "none"}.
    """
    for col, val in (where or {}).items():
        series, opinions = series[series[col] == val], opinions[opinions[col] == val]
    groups = sorted(series[by].unique(), key=lambda g: ("none", "random", "high_degree", "reactive").index(g)
                    if by == "mod_strategy" else g)
    fig, ax = plt.subplots(2, len(groups), figsize=(4.2 * len(groups), 7), sharey="row", squeeze=False)
    for j, g in enumerate(groups):
        sub = series[series[by] == g].copy()
        for name in ("S", "B", "V", "M"):
            sub[name] = sub[name] / sub["n_nodes"]
        mean = sub.groupby("t")[["S", "B", "V", "M"]].mean()
        for name in mean.columns:
            ax[0, j].plot(mean.index, mean[name], label=name)
        label = f"{g * 100:g}%" if by == "initial_node_frac" else g
        ax[0, j].set(title=f"{by} = {label}", xlabel="passo")
        ax[1, j].hist(opinions[opinions[by] == g]["opinion"], bins=30, range=(-1, 1), alpha=0.85)
        ax[1, j].set(xlabel="opinião final")
    ax[0, 0].set_ylabel("fração dos nós")
    ax[0, 0].legend()
    ax[1, 0].set_ylabel("nós (réplicas somadas)")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_summary(df, metric="final_reach", path=None):
    """
    Metric vs. delay τ, one line per strategy, one panel per modularity..
    """
    levels = sorted(df["frac_internal_edges"].unique())
    fig, axes = plt.subplots(1, len(levels), figsize=(4.5 * len(levels), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, fi in zip(axes, levels):
        sub = df[df["frac_internal_edges"] == fi]
        for strat, g in sub.groupby("mod_strategy"):
            m = g.groupby("mod_delay")[metric].agg(["mean", "std", "count"])
            ci = 1.96 * m["std"] / np.sqrt(m["count"])
            ax.errorbar(m.index, m["mean"], yerr=ci, marker="o", capsize=3, label=strat)
        ax.set(title=f"frac. interna = {fi}", xlabel="atraso τ")
    axes[0].set_ylabel(metric)
    axes[-1].legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig
