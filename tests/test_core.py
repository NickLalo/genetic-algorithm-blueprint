import pytest

from ga_blueprint import (
    EvolutionConfig,
    GeneticAlgorithm,
    LandscapeProblem,
    PhraseProblem,
    allocate_counts,
)


class TinyImprovementProblem:
    name = "Tiny continuous improvements"

    def create_genome(self, rng: object) -> float:
        return 0.0

    def fitness(self, genome: float) -> float:
        return genome

    def crossover(self, parent_a: float, parent_b: float, rng: object) -> float:
        return max(parent_a, parent_b)

    def mutate(self, genome: float, rng: object) -> float:
        return genome + 1e-12

    def display(self, genome: float) -> str:
        return str(genome)


def test_allocate_counts_keeps_exact_population_size() -> None:
    counts = allocate_counts(101, (40, 10, 40, 10))

    assert counts == (41, 10, 40, 10)
    assert sum(counts) == 101


def test_default_seed_is_112() -> None:
    assert EvolutionConfig().seed == 112


def test_config_rejects_invalid_generation_mix() -> None:
    with pytest.raises(ValueError, match="add up to 100"):
        EvolutionConfig(
            survive_percent=40,
            crossover_percent=10,
            mutation_percent=40,
            random_percent=5,
        )


def test_config_requires_at_least_one_survivor_after_rounding() -> None:
    with pytest.raises(ValueError, match="produce a survivor"):
        EvolutionConfig(
            population_size=4,
            survive_percent=5,
            crossover_percent=5,
            mutation_percent=5,
            random_percent=85,
        )


@pytest.mark.parametrize("tolerance", [-1.0, float("inf"), float("nan")])
def test_config_rejects_invalid_improvement_tolerance(tolerance: float) -> None:
    with pytest.raises(ValueError, match="improvement_tolerance"):
        EvolutionConfig(improvement_tolerance=tolerance)


def test_stagnation_ignores_sub_tolerance_floating_point_changes() -> None:
    config = EvolutionConfig(
        population_size=4,
        survive_percent=25,
        crossover_percent=0,
        mutation_percent=75,
        random_percent=0,
        max_generations=10,
        stagnation_limit=3,
        target_fitness=None,
        improvement_tolerance=1e-9,
        seed=4,
    )

    result = GeneticAlgorithm(TinyImprovementProblem(), config).run()

    assert result.generations == 3
    assert result.stop_reason == "no fitness improvement for 3 generations"
    assert result.best.fitness > 0


def test_population_does_not_shrink_between_generations() -> None:
    problem = PhraseProblem("abc", alphabet="abc ")
    config = EvolutionConfig(
        population_size=37,
        max_generations=8,
        stagnation_limit=None,
        target_fitness=None,
        seed=7,
    )

    result = GeneticAlgorithm(problem, config).run()

    assert len(result.history) == 9
    assert all(len(snapshot.genomes) == 37 for snapshot in result.history)


def test_snapshots_record_reproduction_provenance() -> None:
    problem = PhraseProblem("blueprint", alphabet="blueprint ")
    config = EvolutionConfig(
        population_size=20,
        survive_percent=20,
        crossover_percent=20,
        mutation_percent=40,
        random_percent=20,
        max_generations=1,
        stagnation_limit=None,
        target_fitness=None,
        seed=5,
    )

    result = GeneticAlgorithm(problem, config).run()
    initial, evolved = result.history

    assert set(initial.creation_methods) == {"initial"}
    assert len(evolved.creation_methods) == config.population_size
    assert {
        method: evolved.creation_methods.count(method)
        for method in set(evolved.creation_methods)
    } == {
        "survivor": 4,
        "crossover": 4,
        "mutation": 8,
        "new": 4,
    }
    assert all(
        len(changed_indices) == 1
        for method, changed_indices in zip(
            evolved.creation_methods, evolved.changed_gene_indices
        )
        if method == "mutation"
    )
    assert all(
        len(changed_indices) == len(problem.target)
        for method, changed_indices in zip(
            evolved.creation_methods, evolved.changed_gene_indices
        )
        if method == "new"
    )


def test_runs_are_reproducible_from_the_seed() -> None:
    problem = PhraseProblem("blueprint", alphabet="blueprint ")
    config = EvolutionConfig(
        population_size=50,
        max_generations=12,
        stagnation_limit=None,
        target_fitness=None,
        seed=99,
    )

    first = GeneticAlgorithm(problem, config).run()
    second = GeneticAlgorithm(problem, config).run()

    assert [item.best_genome for item in first.history] == [
        item.best_genome for item in second.history
    ]
    assert [item.best_fitness for item in first.history] == [
        item.best_fitness for item in second.history
    ]


def test_target_can_stop_at_initial_population() -> None:
    problem = PhraseProblem("a", alphabet="a")
    config = EvolutionConfig(target_fitness=problem.maximum_fitness)

    result = GeneticAlgorithm(problem, config).run()

    assert result.generations == 0
    assert result.stop_reason == "target fitness reached"


def test_phrase_adds_unfamiliar_target_characters_to_its_alphabet() -> None:
    problem = PhraseProblem("Hi, 2!")

    assert {",", "2", "!"}.issubset(problem.alphabet)


def test_landscape_genomes_stay_in_bounds() -> None:
    problem = LandscapeProblem(lower_bound=-2, upper_bound=2, mutation_scale=10)
    config = EvolutionConfig(
        population_size=30,
        max_generations=10,
        stagnation_limit=None,
        seed=3,
    )

    result = GeneticAlgorithm(problem, config).run()

    assert all(
        -2 <= coordinate <= 2
        for snapshot in result.history
        for genome in snapshot.genomes
        for coordinate in genome
    )


def test_landscape_reference_peak_matches_the_benchmark_maximum() -> None:
    problem = LandscapeProblem()

    assert problem.reference_peak_fitness == pytest.approx(1.2426702040765907)
    assert problem.goal_fitness == pytest.approx(
        problem.reference_peak_fitness * 0.995
    )


def test_landscape_goal_tolerance_is_validated() -> None:
    with pytest.raises(ValueError, match="goal_tolerance_percent"):
        LandscapeProblem(goal_tolerance_percent=-0.1)
    with pytest.raises(ValueError, match="goal_tolerance_percent"):
        LandscapeProblem(goal_tolerance_percent=100)
