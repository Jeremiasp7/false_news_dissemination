import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.configuration import SCENARIO_STRATEGIES, Params
from src.experiments import build_grid, build_scenario_seeds, build_scenario_strategies, run_grid, run_scenario
from src.metrics import summarize
from src.model import Simulation
from src.network import generate_network, modularity_of_communities
from src.plots import plot_run, plot_scenario_seeds, plot_scenario_strategies, plot_states_opinions, plot_summary

OUT = Path("results")
OUT.mkdir(exist_ok=True)


SUMMARY_COLS = ["final_reach", "peak_B", "t_peak", "removed_frac", "opinion_var", "esteban_ray", "opinion_between_comm"]


def _print_summary(df, by):
    table = df.groupby(by)[SUMMARY_COLS].agg(["mean", "std"]).round(3)
    print(table.to_string())


def scenarios(args):
    base = Params()

    print("Cenário 1: configuração base x 4 estratégias de moderação")
    cfgs = build_scenario_strategies(base, reps=args.reps)
    print(f"  {len(cfgs)} simulações ({args.reps} por estratégia)")
    df1, series1, ops1 = run_scenario(cfgs, workers=args.workers)
    df1.to_csv(OUT / "cenario_estrategias.csv", index=False)
    series1.to_csv(OUT / "cenario_estrategias_series.csv", index=False)
    ops1.to_csv(OUT / "cenario_estrategias_opinioes.csv", index=False)
    plot_states_opinions(series1, ops1, by="mod_strategy", path=OUT / "cenario_estrategias_estados_opinioes.png",
                         title="Cenário 1: estados ao longo do tempo e distribuição final de opiniões")
    plot_scenario_strategies(df1, series1, OUT / "cenario_estrategias.png")
    _print_summary(df1, ["mod_strategy"])

    print("\nCenário 2: B inicial variando (0,1% / 1% / 5% / 10%) x 4 estratégias")
    cfgs = build_scenario_seeds(base, reps=args.reps)
    print(f"  {len(cfgs)} simulações ({args.reps} por combinação)")
    df2, series2, ops2 = run_scenario(cfgs, workers=args.workers)
    df2.to_csv(OUT / "cenario_sementes.csv", index=False)
    series2.to_csv(OUT / "cenario_sementes_series.csv", index=False)
    ops2.to_csv(OUT / "cenario_sementes_opinioes.csv", index=False)
    for strat in SCENARIO_STRATEGIES:
        plot_states_opinions(series2, ops2, by="initial_node_frac", where={"mod_strategy": strat},
                             path=OUT / f"cenario_sementes_estados_opinioes_{strat}.png",
                             title=f"Cenário 2 (moderação: {strat}): estados e opiniões finais")
    plot_scenario_seeds(df2, OUT / "cenario_sementes.png")
    _print_summary(df2, ["initial_node_frac", "mod_strategy"])
    print(f"\nResultados salvos em {OUT}/")


def demo(args):
    params = replace(Params(), mod_strategy=args.mod_strategy, mod_delay=args.mod_delay,
                     frac_internal_edges=args.frac_internal_edges, base_sharing_prob=args.base_sharing_prob,
                     seed=args.seed)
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
    d.add_argument("--frac_internal_edges", type=float, default=Params().frac_internal_edges)
    d.add_argument("--base_sharing_prob", type=float, default=Params().base_sharing_prob)
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(fn=demo)
    g = sub.add_parser("grid")
    g.add_argument("--reps", type=int, default=30)
    g.add_argument("--workers", type=int, default=4)
    g.set_defaults(fn=grid)
    sc = sub.add_parser("scenarios")
    sc.add_argument("--reps", type=int, default=10)
    sc.add_argument("--workers", type=int, default=4)
    sc.set_defaults(fn=scenarios)
    a = ap.parse_args()
    a.fn(a)