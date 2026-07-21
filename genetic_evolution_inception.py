"""A lightweight local parameter search for the original "inception" idea.

This deliberately uses no hosted tracking service.  For a small blueprint, a
deterministic local search and an optional CSV are enough; the returned rows can
be logged to MLflow later without coupling the core algorithm to it.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path
import random

from ga_blueprint import EvolutionConfig, GeneticAlgorithm, PhraseProblem


@dataclass(frozen=True)
class SweepResult:
    trial: int
    survive_percent: int
    crossover_percent: int
    mutation_percent: int
    random_percent: int
    best_fitness: float
    generations: int
    elapsed_seconds: float


def random_mix(rng: random.Random) -> tuple[int, int, int, int]:
    """Draw four five-point percentages, keeping at least 5% survivors."""

    cut_points = sorted(rng.sample(range(5, 100, 5), 3))
    return (
        cut_points[0],
        cut_points[1] - cut_points[0],
        cut_points[2] - cut_points[1],
        100 - cut_points[2],
    )


def run_local_sweep(
    target: str = "Hello world",
    trials: int = 12,
    population_size: int = 120,
    max_generations: int = 250,
    seed: int = 112,
) -> list[SweepResult]:
    problem = PhraseProblem(target)
    rng = random.Random(seed)
    rows = []
    for trial in range(1, trials + 1):
        survive, crossover, mutation, random_new = random_mix(rng)
        config = EvolutionConfig(
            population_size=population_size,
            survive_percent=survive,
            crossover_percent=crossover,
            mutation_percent=mutation,
            random_percent=random_new,
            max_generations=max_generations,
            stagnation_limit=max(30, max_generations // 3),
            target_fitness=problem.maximum_fitness,
            seed=seed,
        )
        result = GeneticAlgorithm(problem, config).run()
        rows.append(
            SweepResult(
                trial=trial,
                survive_percent=survive,
                crossover_percent=crossover,
                mutation_percent=mutation,
                random_percent=random_new,
                best_fitness=result.best.fitness,
                generations=result.generations,
                elapsed_seconds=result.elapsed_seconds,
            )
        )
    return sorted(rows, key=lambda row: (-row.best_fitness, row.generations))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a small local GA parameter search"
    )
    parser.add_argument("--target", default="Hello world")
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = run_local_sweep(target=args.target, trials=args.trials)
    best = rows[0]
    print(
        f"Best mix: {best.survive_percent}% survive, {best.crossover_percent}% crossover, "
        f"{best.mutation_percent}% mutation, {best.random_percent}% new"
    )
    print(f"Fitness {best.best_fitness:.0f} after {best.generations} generations")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=asdict(rows[0]).keys())
            writer.writeheader()
            writer.writerows(asdict(row) for row in rows)
        print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
