"""
main.py - TSP Lab 12: All algorithms comparison.

Runs BKT, NN, HC, SA (pure + simanneal), GA on a shared instance.
Generates comparison plots and individual algorithm visualizations.

Usage:
    python main.py
    python main.py --n 12 --seed 42
    python main.py --benchmark
"""

import argparse
import sys
import os
import time

sys.path.insert(0, os.path.dirname(__file__))

from io_utils import genereaza_matrice_aleatorie, afiseaza_matrice
from backtracking import rezolva_tsp_backtracking
from nearest_neighbor import rezolva_tsp_nn_multistart
from hill_climbing import rezolva_tsp_hc
from simulated_annealing import SimulatedAnnealing, rezolva_tsp_simanneal
from genetic_algorithm import rezolva_tsp_ga
from visualization import (
    plot_comparison_bar,
    plot_convergence_sa,
    plot_acceptance_probability,
    plot_ga_convergence,
    plot_ga_population_study,
    plot_ga_mutation_study,
    plot_heatmap_distance,
)


def ruleaza_comparatie(n: int = 12, seed: int = 42) -> None:
    """Runs all five TSP algorithms on the same instance and compares results.

    Args:
        n: Number of cities.
        seed: Random seed for instance generation.
    """
    print(f"\n{'='*60}")
    print(f" TSP Comparison | N={n} cities | seed={seed}")
    print(f"{'='*60}\n")

    matrice = genereaza_matrice_aleatorie(n, seed=seed)
    afiseaza_matrice(n, matrice)
    plot_heatmap_distance(matrice, titlu=f"Distance matrix (N={n})")

    labels, costs, times_list = [], [], []

    # ── BKT ──────────────────────────────────────────────────────────────────
    print("--- Backtracking (mode=toate) ---")
    traseu, cost, nr_sol, t = rezolva_tsp_backtracking(n, matrice, mod='toate')
    print(f"Route:    {' -> '.join(map(str, traseu))} -> {traseu[0]}")
    print(f"Cost:     {cost}")
    print(f"Solutions found: {nr_sol}")
    print(f"Time:     {t:.4f}s\n")
    labels.append('BKT'); costs.append(cost); times_list.append(t)

    # ── NN ───────────────────────────────────────────────────────────────────
    print("--- Nearest Neighbour (multistart) ---")
    t0 = time.perf_counter()
    traseu_nn, cost_nn, _ = rezolva_tsp_nn_multistart(n, matrice)
    t_nn = time.perf_counter() - t0
    print(f"Route:    {' -> '.join(map(str, traseu_nn))} -> {traseu_nn[0]}")
    print(f"Cost:     {cost_nn}")
    print(f"Time:     {t_nn:.4f}s\n")
    labels.append('NN'); costs.append(cost_nn); times_list.append(t_nn)

    # ── HC ───────────────────────────────────────────────────────────────────
    print("--- Hill Climbing (random restarts, simpleai) ---")
    t0 = time.perf_counter()
    traseu_hc, cost_hc = rezolva_tsp_hc(n, matrice, reporniri=20)
    t_hc = time.perf_counter() - t0
    print(f"Route:    {' -> '.join(map(str, traseu_hc))} -> {traseu_hc[0]}")
    print(f"Cost:     {cost_hc}")
    print(f"Time:     {t_hc:.4f}s\n")
    labels.append('HC'); costs.append(cost_hc); times_list.append(t_hc)

    # ── SA pure Python ────────────────────────────────────────────────────────
    print("--- Simulated Annealing (pure Python) ---")
    sa = SimulatedAnnealing(matrice, T_max=5000, T_min=0.1,
                            alpha=0.995, iterations_per_temp=100)
    t0 = time.perf_counter()
    traseu_sa, cost_sa = sa.solve(start_with_nn=True)
    t_sa = time.perf_counter() - t0
    print(f"Route:    {' -> '.join(map(str, traseu_sa))} -> {traseu_sa[0]}")
    print(f"Cost:     {cost_sa:.2f}")
    print(f"Time:     {t_sa:.4f}s\n")
    labels.append('SA'); costs.append(cost_sa); times_list.append(t_sa)
    plot_convergence_sa(sa.cost_history, sa.best_history, sa.temp_history)

    # ── SA simanneal ──────────────────────────────────────────────────────────
    print("--- Simulated Annealing (simanneal library) ---")
    traseu_sim, cost_sim, t_sim = rezolva_tsp_simanneal(
        n, matrice, T_max=10000, T_min=1, steps=50000
    )
    print(f"Route:    {' -> '.join(map(str, traseu_sim))} -> {traseu_sim[0]}")
    print(f"Cost:     {cost_sim:.2f}")
    print(f"Time:     {t_sim:.4f}s\n")
    labels.append('SA-lib'); costs.append(cost_sim); times_list.append(t_sim)

    # ── GA ───────────────────────────────────────────────────────────────────
    print("--- Genetic Algorithm (PyGAD, OX crossover) ---")
    traseu_ga, cost_ga, t_ga, ga_inst = rezolva_tsp_ga(
        n, matrice,
        pop_size=100, n_generatii=500,
        rata_mutatie=50, verbose=True,
    )
    labels.append('GA'); costs.append(cost_ga); times_list.append(t_ga)
    plot_ga_convergence(ga_inst, titlu=f"GA convergence (N={n})")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"{'Algorithm':<12} {'Cost':>10} {'Time':>10}")
    print(f"{'-'*35}")
    for lbl, c, t in zip(labels, costs, times_list):
        print(f"{lbl:<12} {c:>10.1f} {t:>9.3f}s")
    print(f"{'='*55}")

    plot_comparison_bar(labels, costs, times_list,
                        titlu=f"TSP Algorithm Comparison (N={n})")
    plot_acceptance_probability()


def ruleaza_studiu_ga(n: int = 12, seed: int = 42) -> None:
    """Runs GA parameter studies (population size and mutation rate).

    Args:
        n: Number of cities.
        seed: Random seed.
    """
    from genetic_algorithm import rezolva_tsp_ga
    from visualization import plot_ga_population_study, plot_ga_mutation_study

    matrice = genereaza_matrice_aleatorie(n, seed=seed)

    print("\n--- GA Study: Population Size ---")
    pop_sizes = [20, 50, 100, 200]
    costs_pop, times_pop, curves_pop = [], [], []
    for pop in pop_sizes:
        _, c, t, ga_i = rezolva_tsp_ga(n, matrice, pop_size=pop,
                                        n_generatii=300, rata_mutatie=40,
                                        verbose=False)
        costs_pop.append(c)
        times_pop.append(t)
        curves_pop.append([-f for f in ga_i.best_solutions_fitness])
        print(f"  pop={pop:<4}  cost={c:.1f}  time={t:.2f}s")
    plot_ga_population_study(pop_sizes, costs_pop, times_pop, curves_pop)

    print("\n--- GA Study: Mutation Rate ---")
    mut_rates = [5, 20, 40, 60, 80, 95]
    costs_mut, curves_mut = [], []
    for mut in mut_rates:
        _, c, _, ga_i = rezolva_tsp_ga(n, matrice, pop_size=100,
                                        n_generatii=300, rata_mutatie=mut,
                                        verbose=False)
        costs_mut.append(c)
        curves_mut.append([-f for f in ga_i.best_solutions_fitness])
        print(f"  mut={mut:<3}%  cost={c:.1f}")
    plot_ga_mutation_study(mut_rates, costs_mut, curves_mut)


def main() -> None:
    parser = argparse.ArgumentParser(description="TSP - Lab 12 all algorithms")
    parser.add_argument('--n', type=int, default=12, help='Number of cities')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--benchmark', action='store_true',
                        help='Run full performance benchmark')
    parser.add_argument('--ga-study', action='store_true',
                        help='Run GA parameter studies')
    args = parser.parse_args()

    if args.benchmark:
        import performance
        performance.ruleaza_experiment()
    elif args.ga_study:
        ruleaza_studiu_ga(n=args.n, seed=args.seed)
    else:
        ruleaza_comparatie(n=args.n, seed=args.seed)
        ruleaza_studiu_ga(n=args.n, seed=args.seed)


if __name__ == '__main__':
    main()
