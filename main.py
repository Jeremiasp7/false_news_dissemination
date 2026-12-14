import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.configuration import Params
from src.experiments import build_grid, run_grid
from src.metrics import summarize
from src.model import Simulation
from src.network import generate_network, modularity_of_communities
from src.plots import plot_run, plot_summary

OUT = Path("results")
OUT.mkdir(exist_ok=True)


def demo(args):
    params = replace(Params(), mod_strategy=args.mod_strategy, mod_delay=args.mod_delay,
                frac_internal_edges=args.frac_internal_edges, base_sharing_prob=args.base_sharing_prob, seed=args.seed)
    rng = np.random.default_rng(params.seed)
    net = generate_network(params, rng)
    print(f"Rede: {net.n} nós, {net.source.size} arestas, "
          f"modularidade = {modularity_of_communities(net):.3f}")
    sim = Simulation(net, params, rng).run()
    for k, v in summarize(sim).items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    plot_run(sim, OUT / "demo.png")
    print(f"Gráfico salvo em {OUT / 'demo.png'}")


def grid(args):
    cfgs = build_grid(Params(), reps=args.reps)
    print(f"{len(cfgs)} simulações...")
    df = run_grid(cfgs, workers=args.workers)
    df.to_csv(OUT / "resultados.csv", index=False)
    for m in ("final_reach", "peak_B", "opinion_var", "esteban_ray"):
        plot_summary(df, m, OUT / f"resumo_{m}.png")
    print(f"Resultados salvos em {OUT}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--mod_strategy", default="none")
    d.add_argument("--mod_delay", type=int, default=3)
    d.add_argument("--frac_internal_edges", type=float, default=0.65)
    d.add_argument("--base_sharing_prob", type=float, default=0.2)
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(fn=demo)
    g = sub.add_parser("grid")
    g.add_argument("--reps", type=int, default=30)
    g.add_argument("--workers", type=int, default=4)
    g.set_defaults(fn=grid)
    a = ap.parse_args()
    a.fn(a)
