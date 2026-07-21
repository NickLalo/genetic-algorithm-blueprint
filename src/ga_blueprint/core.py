"""The reusable genetic algorithm engine.

The evolution strategy intentionally follows the original project: keep some
survivors, create children by crossover, create mutants, and inject entirely
new individuals on every generation.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
import random
import statistics
import time
from typing import Generic, Protocol, TypeVar


Genome = TypeVar("Genome")


class Problem(Protocol[Genome]):
    """Operations the engine needs for a particular optimization problem."""

    @property
    def name(self) -> str: ...

    def create_genome(self, rng: random.Random) -> Genome: ...

    def fitness(self, genome: Genome) -> float: ...

    def crossover(
        self, parent_a: Genome, parent_b: Genome, rng: random.Random
    ) -> Genome: ...

    def mutate(self, genome: Genome, rng: random.Random) -> Genome: ...

    def display(self, genome: Genome) -> str: ...


@dataclass(frozen=True, slots=True)
class EvolutionConfig:
    """Controls one deterministic evolution run."""

    population_size: int = 100
    survive_percent: int = 40
    crossover_percent: int = 10
    mutation_percent: int = 40
    random_percent: int = 10
    max_generations: int = 200
    stagnation_limit: int | None = 100
    target_fitness: float | None = None
    seed: int = 112
    improvement_tolerance: float = 0.0

    def __post_init__(self) -> None:
        if self.population_size < 4:
            raise ValueError("population_size must be at least 4")
        if self.max_generations < 1:
            raise ValueError("max_generations must be at least 1")
        if self.stagnation_limit is not None and self.stagnation_limit < 1:
            raise ValueError("stagnation_limit must be at least 1 or None")
        if not math.isfinite(self.improvement_tolerance):
            raise ValueError("improvement_tolerance must be finite")
        if self.improvement_tolerance < 0:
            raise ValueError("improvement_tolerance cannot be negative")

        percentages = self.percentages
        if any(percent < 0 for percent in percentages):
            raise ValueError("evolution percentages cannot be negative")
        if sum(percentages) != 100:
            raise ValueError("evolution percentages must add up to 100")
        if self.survive_percent == 0:
            raise ValueError("survive_percent must be greater than zero")
        if allocate_counts(self.population_size, percentages)[0] == 0:
            raise ValueError(
                "the population and survive_percent must produce a survivor"
            )

    @property
    def percentages(self) -> tuple[int, int, int, int]:
        return (
            self.survive_percent,
            self.crossover_percent,
            self.mutation_percent,
            self.random_percent,
        )


@dataclass(slots=True)
class Individual(Generic[Genome]):
    genome: Genome
    fitness: float = 0.0
    born_on: int = 0
    created_by: str = "initial"
    changed_gene_indices: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class GenerationSnapshot(Generic[Genome]):
    generation: int
    best_fitness: float
    average_fitness: float
    fitness_stdev: float
    best_genome: Genome
    genomes: tuple[Genome, ...]
    fitness_scores: tuple[float, ...]
    creation_methods: tuple[str, ...]
    changed_gene_indices: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class EvolutionResult(Generic[Genome]):
    problem_name: str
    config: EvolutionConfig
    history: tuple[GenerationSnapshot[Genome], ...]
    best: Individual[Genome]
    stop_reason: str
    elapsed_seconds: float

    @property
    def generations(self) -> int:
        return self.history[-1].generation


def allocate_counts(
    population_size: int, percentages: tuple[int, ...]
) -> tuple[int, ...]:
    """Turn percentages into exact counts without losing population members."""

    raw_counts = [population_size * percent / 100 for percent in percentages]
    counts = [math.floor(value) for value in raw_counts]
    remainder = population_size - sum(counts)
    order = sorted(
        range(len(raw_counts)),
        key=lambda index: (raw_counts[index] - counts[index], -index),
        reverse=True,
    )
    for index in order[:remainder]:
        counts[index] += 1
    return tuple(counts)


class GeneticAlgorithm(Generic[Genome]):
    """Run the original four-part evolution strategy on any problem."""

    def __init__(self, problem: Problem[Genome], config: EvolutionConfig) -> None:
        self.problem = problem
        self.config = config
        self.rng = random.Random(config.seed)
        self.population: list[Individual[Genome]] = []

    def run(self) -> EvolutionResult[Genome]:
        started_at = time.perf_counter()
        self.population = [
            Individual(self.problem.create_genome(self.rng), created_by="initial")
            for _ in range(self.config.population_size)
        ]
        self._evaluate_and_sort()

        history = [self._snapshot(0)]
        last_meaningful_fitness = history[0].best_fitness
        last_improvement = 0
        stop_reason = "maximum generations reached"

        if self._target_reached(history[0].best_fitness):
            stop_reason = "target fitness reached"
        else:
            for generation in range(1, self.config.max_generations + 1):
                self.population = self._next_generation(generation)
                self._evaluate_and_sort()
                snapshot = self._snapshot(generation)
                history.append(snapshot)

                if (
                    snapshot.best_fitness
                    > last_meaningful_fitness + self.config.improvement_tolerance
                ):
                    last_meaningful_fitness = snapshot.best_fitness
                    last_improvement = generation

                if self._target_reached(snapshot.best_fitness):
                    stop_reason = "target fitness reached"
                    break
                if (
                    self.config.stagnation_limit is not None
                    and generation - last_improvement >= self.config.stagnation_limit
                ):
                    stop_reason = (
                        f"no fitness improvement for "
                        f"{self.config.stagnation_limit} generations"
                    )
                    break

        return EvolutionResult(
            problem_name=self.problem.name,
            config=self.config,
            history=tuple(history),
            best=deepcopy(self.population[0]),
            stop_reason=stop_reason,
            elapsed_seconds=time.perf_counter() - started_at,
        )

    def _next_generation(self, generation: int) -> list[Individual[Genome]]:
        survive_count, crossover_count, mutation_count, random_count = allocate_counts(
            self.config.population_size, self.config.percentages
        )
        survivors = [deepcopy(item) for item in self.population[:survive_count]]
        if not survivors:
            raise RuntimeError("the evolution strategy produced no survivors")
        for survivor in survivors:
            survivor.created_by = "survivor"
            survivor.changed_gene_indices = ()

        crossed = []
        for _ in range(crossover_count):
            parent_a = self.rng.choice(survivors)
            parent_b = self.rng.choice(survivors)
            genome = self.problem.crossover(
                deepcopy(parent_a.genome), deepcopy(parent_b.genome), self.rng
            )
            crossed.append(
                Individual(
                    genome,
                    born_on=generation,
                    created_by="crossover",
                    changed_gene_indices=_changed_gene_indices(parent_a.genome, genome),
                )
            )

        mutated = []
        for _ in range(mutation_count):
            parent = self.rng.choice(survivors)
            genome = self.problem.mutate(deepcopy(parent.genome), self.rng)
            mutated.append(
                Individual(
                    genome,
                    born_on=generation,
                    created_by="mutation",
                    changed_gene_indices=_changed_gene_indices(parent.genome, genome),
                )
            )

        newcomers = [
            Individual(
                self.problem.create_genome(self.rng),
                born_on=generation,
                created_by="new",
                changed_gene_indices=(),
            )
            for _ in range(random_count)
        ]
        for newcomer in newcomers:
            newcomer.changed_gene_indices = _all_gene_indices(newcomer.genome)
        next_population = survivors + crossed + mutated + newcomers
        if len(next_population) != self.config.population_size:
            raise RuntimeError("population size changed while breeding")
        return next_population

    def _evaluate_and_sort(self) -> None:
        for individual in self.population:
            individual.fitness = float(self.problem.fitness(individual.genome))
        self.population.sort(key=lambda individual: individual.fitness, reverse=True)

    def _snapshot(self, generation: int) -> GenerationSnapshot[Genome]:
        scores = [individual.fitness for individual in self.population]
        return GenerationSnapshot(
            generation=generation,
            best_fitness=scores[0],
            average_fitness=statistics.fmean(scores),
            fitness_stdev=statistics.pstdev(scores),
            best_genome=deepcopy(self.population[0].genome),
            genomes=tuple(deepcopy(item.genome) for item in self.population),
            fitness_scores=tuple(scores),
            creation_methods=tuple(item.created_by for item in self.population),
            changed_gene_indices=tuple(
                item.changed_gene_indices for item in self.population
            ),
        )

    def _target_reached(self, fitness: float) -> bool:
        return (
            self.config.target_fitness is not None
            and fitness >= self.config.target_fitness
        )


def _changed_gene_indices(before: Genome, after: Genome) -> tuple[int, ...]:
    try:
        return tuple(
            index
            for index, (previous, current) in enumerate(zip(before, after))
            if previous != current
        )
    except TypeError:
        return ()


def _all_gene_indices(genome: Genome) -> tuple[int, ...]:
    try:
        return tuple(range(len(genome)))
    except TypeError:
        return ()
