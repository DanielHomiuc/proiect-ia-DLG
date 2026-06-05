"""
visualization.py - Plotting utilities for TSP algorithm comparison.

All functions save PNG files to the outputs/ directory and display inline.
Uses matplotlib and seaborn with Agg backend for headless environments.
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _save(fig: plt.Figure, name: str) -> None:
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_tour(
    matrice: list[list[float]],
    tour: list[int],
    titlu: str = "TSP Tour",
    coord: list[tuple[float, float]] | None = None,
) -> None:
    """Plots a TSP tour. If coordinates are provided, draws city positions.

    Args:
        matrice: NxN distance matrix (used for cost in title).
        tour: Ordered list of city indices.
        titlu: Plot title.
        coord: Optional list of (x, y) coordinates for each city.
    """
    n = len(tour)
    cost = sum(matrice[tour[i]][tour[(i + 1) % n]] for i in range(n))

    fig, ax = plt.subplots(figsize=(8, 6))

    if coord:
        xs = [coord[c][0] for c in tour] + [coord[tour[0]][0]]
        ys = [coord[c][1] for c in tour] + [coord[tour[0]][1]]
        ax.plot(xs, ys, 'b-o', markersize=8, linewidth=1.5)
        for i, c in enumerate(tour):
            ax.annotate(str(c), (coord[c][0], coord[c][1]),
                        textcoords="offset points", xytext=(6, 4), fontsize=9)
    else:
        route = tour + [tour[0]]
        for i in range(len(route) - 1):
            ax.annotate("", xy=(route[i + 1], 0), xytext=(route[i], 0),
                        arrowprops=dict(arrowstyle="->", color='steelblue'))
        ax.set_yticks([])
        ax.set_xlabel("City index (sequential)")

    ax.set_title(f"{titlu}\nTotal cost: {cost:.2f}")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, f"tour_{titlu.replace(' ', '_')}.png")


def plot_comparison_bar(
    labels: list[str],
    costs: list[float],
    times: list[float],
    titlu: str = "Algorithm Comparison",
) -> None:
    """Bar chart comparing costs and runtimes across algorithms.

    Args:
        labels: Algorithm names.
        costs: Best cost per algorithm.
        times: Elapsed time in seconds per algorithm.
        titlu: Overall figure title.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))

    bars1 = ax1.bar(labels, costs, color=colors, edgecolor='black', alpha=0.85)
    ax1.set_ylabel("Best tour cost")
    ax1.set_title("Solution Quality")
    for bar, val in zip(bars1, costs):
        ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.01,
                 f"{val:.1f}", ha='center', va='bottom', fontsize=9)

    bars2 = ax2.bar(labels, times, color=colors, edgecolor='black', alpha=0.85)
    ax2.set_ylabel("Time (seconds)")
    ax2.set_title("Runtime")
    for bar, val in zip(bars2, times):
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.01,
                 f"{val:.2f}s", ha='center', va='bottom', fontsize=9)

    plt.suptitle(titlu, fontsize=13, fontweight='bold')
    plt.tight_layout()
    _save(fig, f"comparison_{titlu.replace(' ', '_')}.png")


def plot_convergence_sa(
    cost_history: list[float],
    best_history: list[float],
    temp_history: list[float],
) -> None:
    """Plots SA convergence: cost vs iteration and temperature schedule.

    Args:
        cost_history: Current solution cost per SA temperature step.
        best_history: Best solution cost per SA temperature step.
        temp_history: Temperature per step.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(cost_history, alpha=0.5, linewidth=1, color='steelblue', label='Current')
    ax1.plot(best_history, linewidth=2, color='tomato', label='Best')
    ax1.set_xlabel("Temperature step")
    ax1.set_ylabel("Tour cost")
    ax1.set_title("SA - Cost convergence")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.semilogy(temp_history, color='darkorange', linewidth=1.5)
    ax2.set_xlabel("Temperature step")
    ax2.set_ylabel("Temperature (log scale)")
    ax2.set_title("SA - Cooling schedule")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    _save(fig, "sa_convergence.png")


def plot_acceptance_probability() -> None:
    """Plots Metropolis acceptance probability P=exp(-dE/T) for several temperatures.

    Illustrates how temperature controls exploration vs exploitation.
    """
    delta_e = np.linspace(0, 500, 300)
    temps = [5000, 1000, 200, 50, 10]
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(temps)))

    fig, ax = plt.subplots(figsize=(9, 5))
    for T, color in zip(temps, colors):
        p = np.exp(-delta_e / T)
        ax.plot(delta_e, p, linewidth=2, color=color, label=f"T={T}")

    ax.set_xlabel("Deterioration ΔE")
    ax.set_ylabel("Acceptance probability P")
    ax.set_title("Metropolis criterion: P = exp(−ΔE / T)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, "sa_acceptance_probability.png")


def plot_ga_convergence(
    ga_instance,
    titlu: str = "GA - Convergence curve",
) -> None:
    """Plots GA best solution distance per generation.

    Args:
        ga_instance: Fitted PyGAD GA object.
        titlu: Plot title.
    """
    distante = [-f for f in ga_instance.best_solutions_fitness]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(distante, color='steelblue', linewidth=1.5)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best tour cost")
    ax.set_title(titlu)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, f"ga_convergence_{titlu.replace(' ', '_')[:30]}.png")


def plot_ga_population_study(
    pop_sizes: list[int],
    costs: list[float],
    times: list[float],
    convergence_curves: list[list[float]],
) -> None:
    """Plots GA population size study: convergence curves + cost/time bars.

    Args:
        pop_sizes: List of population sizes tested.
        costs: Best cost per configuration.
        times: Elapsed time per configuration.
        convergence_curves: List of best-fitness-per-generation lists.
    """
    colors = plt.cm.tab10(np.linspace(0, 1, len(pop_sizes)))
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    for i, (pop, curve, color) in enumerate(zip(pop_sizes, convergence_curves, colors)):
        axes[0].plot(curve, color=color, linewidth=1.5, label=f"pop={pop}")

    axes[0].set_xlabel("Generation")
    axes[0].set_ylabel("Best tour cost")
    axes[0].set_title("Convergence curves - population size")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    bars1 = axes[1].bar([str(p) for p in pop_sizes], costs,
                        color=colors, edgecolor='black', alpha=0.85)
    axes[1].set_xlabel("Population size")
    axes[1].set_ylabel("Best cost")
    axes[1].set_title("Solution quality vs population size")
    for bar, val in zip(bars1, costs):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val * 1.01,
                     f"{val:.1f}", ha='center', va='bottom', fontsize=9)

    bars2 = axes[2].bar([str(p) for p in pop_sizes], times,
                        color=colors, edgecolor='black', alpha=0.85)
    axes[2].set_xlabel("Population size")
    axes[2].set_ylabel("Time (s)")
    axes[2].set_title("Runtime vs population size")
    for bar, val in zip(bars2, times):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val * 1.01,
                     f"{val:.2f}s", ha='center', va='bottom', fontsize=9)

    plt.suptitle("GA Study: Impact of Population Size", fontsize=13, fontweight='bold')
    plt.tight_layout()
    _save(fig, "ga_population_study.png")


def plot_ga_mutation_study(
    mut_rates: list[int],
    costs: list[float],
    convergence_curves: list[list[float]],
) -> None:
    """Plots GA mutation rate study: convergence curves + final cost bar.

    Args:
        mut_rates: List of mutation rates tested (percentages).
        costs: Best cost per configuration.
        convergence_curves: Best-fitness-per-generation lists.
    """
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(mut_rates)))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for mut, curve, color in zip(mut_rates, convergence_curves, colors):
        ax1.plot(curve, color=color, linewidth=1.5, label=f"mut={mut}%")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Best tour cost")
    ax1.set_title("Convergence curves - mutation rate")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    bars = ax2.bar([str(m) + '%' for m in mut_rates], costs,
                   color=colors, edgecolor='black', alpha=0.85)
    ax2.set_xlabel("Mutation rate")
    ax2.set_ylabel("Best cost")
    ax2.set_title("Final cost vs mutation rate")
    for bar, val in zip(bars, costs):
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.01,
                 f"{val:.1f}", ha='center', va='bottom', fontsize=9)

    plt.suptitle("GA Study: Impact of Mutation Rate", fontsize=13, fontweight='bold')
    plt.tight_layout()
    _save(fig, "ga_mutation_study.png")


def plot_performance_comparison(
    n_values_bt: list[int],
    times_bt: list[float],
    n_values_heuristic: list[int],
    times_nn: list[float],
    times_hc: list[float],
    times_sa: list[float],
    times_ga: list[float],
) -> None:
    """Plots runtime comparison across all algorithms (linear + log scale).

    Args:
        n_values_bt: N values used for backtracking.
        times_bt: BKT runtimes.
        n_values_heuristic: N values used for heuristic algorithms.
        times_nn: NN runtimes.
        times_hc: HC runtimes.
        times_sa: SA runtimes.
        times_ga: GA runtimes.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for ax in (ax1, ax2):
        ax.plot(n_values_bt, times_bt, 'o-', color='crimson',
                linewidth=2, markersize=7, label='Backtracking')
        ax.plot(n_values_heuristic, times_nn, 's--', color='steelblue',
                linewidth=2, markersize=6, label='Nearest Neighbour')
        ax.plot(n_values_heuristic, times_hc, '^--', color='seagreen',
                linewidth=2, markersize=6, label='Hill Climbing')
        ax.plot(n_values_heuristic, times_sa, 'D--', color='darkorange',
                linewidth=2, markersize=6, label='Simulated Annealing')
        ax.plot(n_values_heuristic, times_ga, 'P--', color='purple',
                linewidth=2, markersize=6, label='Genetic Algorithm')
        ax.set_xlabel("Number of cities (N)")
        ax.legend()
        ax.grid(True, alpha=0.3)

    ax1.set_ylabel("Time (seconds)")
    ax1.set_title("Runtime comparison - linear scale")
    ax2.set_yscale('log')
    ax2.set_ylabel("Time (seconds) - log scale")
    ax2.set_title("Runtime comparison - log scale")

    plt.suptitle("TSP Algorithm Performance Comparison", fontsize=13, fontweight='bold')
    plt.tight_layout()
    _save(fig, "performance_comparison.png")


def plot_heatmap_distance(matrice: list[list[float]], titlu: str = "Distance matrix") -> None:
    """Heatmap of the distance matrix.

    Args:
        matrice: NxN distance matrix.
        titlu: Plot title.
    """
    n = len(matrice)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        matrice, annot=(n <= 15), fmt='.0f',
        cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Distance'},
    )
    ax.set_title(titlu)
    ax.set_xlabel("City")
    ax.set_ylabel("City")
    plt.tight_layout()
    _save(fig, "heatmap_distance.png")
