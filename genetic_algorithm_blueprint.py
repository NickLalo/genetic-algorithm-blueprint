"""Compatibility entry point for the original phrase-evolution prototype.

New projects should import from :mod:`ga_blueprint`.  The familiar ``Population``
interface remains here so old experiments and the original command still work.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import random
import string
import webbrowser

import plotly.graph_objects as go

from ga_blueprint import (
    EvolutionConfig,
    EvolutionResult,
    GeneticAlgorithm,
    PhraseProblem,
)
from ga_blueprint.core import allocate_counts


DEFAULT_TARGET = "Genetic Algorithm"
DEFAULT_ALPHABET = f"{string.ascii_lowercase} {string.ascii_uppercase}"


def create_individuals_genes(number_of_genes: int = 16) -> str:
    """Create a random sequence using the original project's alphabet."""

    return "".join(random.choice(DEFAULT_ALPHABET) for _ in range(number_of_genes))


@dataclass
class Individual:
    number_of_genes: int = 16
    born_on: int = 0
    created_by: str = "new individual"
    sequence: str = ""
    fitness: float = 0.0

    def __post_init__(self) -> None:
        if not self.sequence:
            self.sequence = create_individuals_genes(self.number_of_genes)


class Population:
    """A small adapter around the reusable engine with the original run options."""

    def __init__(
        self,
        population_size: int = 100,
        target: str = DEFAULT_TARGET,
        seed: int = 112,
    ) -> None:
        self.population_size = population_size
        self.target = target
        self.seed = seed
        self.fitness_score_cutoff = len(target)
        self.sequences: list[Individual] = []
        self.fitness_scores: list[float] = []
        self.generation = 0
        self.static_evolution = True
        self.evolution_params: dict[str, int] = {}
        self.highest_score = 0.0
        self.average_score = 0.0
        self.stddev_score = 0.0
        self.highest_score_list: list[float] = []
        self.average_score_list: list[float] = []
        self.stddev_score_list: list[float] = []
        self.reason_evolution_stopped = "Evolution has not started."
        self.total_time = 0.0
        self.result: EvolutionResult[str] | None = None

    def run(
        self,
        early_stopping_condition: int | None = None,
        max_generations: int | None = None,
        static_evolution: bool = True,
        unbounded_fitness_score: bool = False,
        evolution_params: dict[str, int] | None = None,
        create_plot_bool: bool = True,
        show_plot_on_completion: bool = False,
        print_single_line_progress_info: bool = True,
        print_reason_evolution_stopped: bool = True,
    ) -> EvolutionResult[str]:
        params = evolution_params or {
            "survive_percent": 40,
            "crossover_percent": 10,
            "mutate_percent": 40,
            "new_percent": 10,
        }
        problem = PhraseProblem(self.target)
        config = EvolutionConfig(
            population_size=self.population_size,
            survive_percent=params["survive_percent"],
            crossover_percent=params["crossover_percent"],
            mutation_percent=params["mutate_percent"],
            random_percent=params["new_percent"],
            max_generations=max_generations or 200,
            stagnation_limit=early_stopping_condition,
            target_fitness=None if unbounded_fitness_score else problem.maximum_fitness,
            seed=self.seed,
        )
        self.static_evolution = static_evolution
        self.evolution_params = dict(params)
        self.result = GeneticAlgorithm(problem, config).run()
        self._copy_result_to_legacy_attributes()

        if print_single_line_progress_info:
            for snapshot in self.result.history:
                print(
                    f"generation: {snapshot.generation:>3} "
                    f"best sequence: {snapshot.best_genome} "
                    f"highest score: {snapshot.best_fitness:>4.0f} "
                    f"average score: {snapshot.average_fitness:>6.2f}"
                )
        if print_reason_evolution_stopped:
            print(self.reason_evolution_stopped)
        print(
            f"\nEvolution complete in {self.generation} generations "
            f"after {self.convert_to_readable_time_string(self.total_time)}"
        )
        if create_plot_bool:
            self.create_plot(show_plot_on_completion)
        return self.result

    def _copy_result_to_legacy_attributes(self) -> None:
        assert self.result is not None
        history = self.result.history
        final = history[-1]
        self.generation = self.result.generations
        self.fitness_scores = list(final.fitness_scores)
        self.sequences = [
            Individual(
                number_of_genes=len(sequence),
                sequence=sequence,
                fitness=fitness,
            )
            for sequence, fitness in zip(final.genomes, final.fitness_scores)
        ]
        self.highest_score_list = [snapshot.best_fitness for snapshot in history]
        self.average_score_list = [snapshot.average_fitness for snapshot in history]
        self.stddev_score_list = [snapshot.fitness_stdev for snapshot in history]
        self.highest_score = final.best_fitness
        self.average_score = final.average_fitness
        self.stddev_score = final.fitness_stdev
        self.reason_evolution_stopped = self.result.stop_reason
        self.total_time = self.result.elapsed_seconds

    def create_plot(self, show_plot_on_completion: bool = False) -> Path:
        if self.result is None:
            raise RuntimeError("run the population before creating a plot")
        generations = [snapshot.generation for snapshot in self.result.history]
        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=generations,
                y=self.average_score_list,
                name="Average fitness",
                line={"color": "#7d89a8"},
            )
        )
        figure.add_trace(
            go.Scatter(
                x=generations,
                y=self.highest_score_list,
                name="Best fitness",
                line={"color": "#f3a712", "width": 3},
            )
        )
        figure.update_layout(
            title="Genetic Algorithm Evolution",
            xaxis_title="Generation",
            yaxis_title="Fitness",
            template="plotly_dark",
        )
        plot_directory = Path("Plots")
        plot_directory.mkdir(exist_ok=True)
        timestamp = datetime.now().astimezone().strftime("D%Y-%m-%d__T%H-%M-%S")
        output_path = plot_directory / f"{timestamp}Genetic_Algorithm_Evolution.html"
        figure.write_html(output_path, include_plotlyjs="cdn")
        if show_plot_on_completion:
            webbrowser.open(output_path.resolve().as_uri())
        print(f"Plot saved to {output_path}")
        return output_path

    @staticmethod
    def percentage_to_index(
        num_of_sequences: int, percent_list: list[int]
    ) -> tuple[list[int], list[list[int]]]:
        counts = list(allocate_counts(num_of_sequences, tuple(percent_list)))
        ranges = []
        current_position = 0
        for count in counts:
            ranges.append([current_position, current_position + count])
            current_position += count
        return counts, ranges

    @staticmethod
    def convert_to_readable_time_string(total_seconds: float) -> str:
        if total_seconds < 60:
            return f"{total_seconds:.3f} seconds"
        minutes, seconds = divmod(total_seconds, 60)
        if minutes < 60:
            return f"{int(minutes)} minutes and {seconds:.3f} seconds"
        hours, minutes = divmod(minutes, 60)
        return f"{int(hours)} hours, {int(minutes)} minutes, and {seconds:.3f} seconds"


if __name__ == "__main__":
    Population(population_size=100).run(
        max_generations=200,
        early_stopping_condition=100,
        show_plot_on_completion=False,
    )
