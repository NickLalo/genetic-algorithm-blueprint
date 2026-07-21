from genetic_algorithm_blueprint import Population


def test_legacy_population_adapter_runs_without_shrinking() -> None:
    population = Population(population_size=20, target="ab", seed=10)

    result = population.run(
        max_generations=3,
        unbounded_fitness_score=True,
        create_plot_bool=False,
        print_single_line_progress_info=False,
        print_reason_evolution_stopped=False,
    )

    assert result.generations == 3
    assert len(population.sequences) == 20
