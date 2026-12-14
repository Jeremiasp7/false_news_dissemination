"""Gráficos básicos."""
import matplotlib.pyplot as plt
import numpy as np

from .model import Simulation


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
