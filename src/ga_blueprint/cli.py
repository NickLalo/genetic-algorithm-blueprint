"""Command-line entry point for quick, non-UI runs."""

from __future__ import annotations

import argparse

from .core import EvolutionConfig, GeneticAlgorithm
from .problems import LandscapeProblem, PhraseProblem


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a genetic algorithm example")
    parser.add_argument(
        "demo", nargs="?", choices=("phrase", "landscape"), default="phrase"
    )
    parser.add_argument(
        "--target", default="Genetic Algorithm", help="phrase demo target"
    )
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--stagnation", type=int, default=100)
    parser.add_argument("--seed", type=int, default=112)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.demo == "phrase":
        problem = PhraseProblem(args.target)
        target_fitness = problem.maximum_fitness
        improvement_tolerance = 0.0
    else:
        problem = LandscapeProblem()
        target_fitness = problem.reference_peak_fitness - 1e-5
        improvement_tolerance = 1e-6

    config = EvolutionConfig(
        population_size=args.population,
        max_generations=args.generations,
        stagnation_limit=args.stagnation,
        target_fitness=target_fitness,
        seed=args.seed,
        improvement_tolerance=improvement_tolerance,
    )
    result = GeneticAlgorithm(problem, config).run()
    print(f"Problem: {result.problem_name}")
    print(f"Best: {problem.display(result.best.genome)}")
    print(f"Fitness: {result.best.fitness:.4f}")
    print(f"Generations: {result.generations}")
    print(f"Stopped: {result.stop_reason}")
    print(f"Elapsed: {result.elapsed_seconds:.3f}s")


if __name__ == "__main__":
    main()
