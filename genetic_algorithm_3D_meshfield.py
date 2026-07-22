"""Command-line version of the original 3D meshfield idea.

Use ``uv run streamlit run app.py`` for the interactive surface and generation
scrubber.  This file remains a quick script for the original workflow.
"""

from ga_blueprint import EvolutionConfig, GeneticAlgorithm, LandscapeProblem


if __name__ == "__main__":
    problem = LandscapeProblem(seed=112)
    config = EvolutionConfig(
        population_size=30,
        survive_percent=20,
        crossover_percent=15,
        mutation_percent=25,
        random_percent=40,
        max_generations=200,
        stagnation_limit=80,
        target_fitness=problem.goal_fitness,
        improvement_tolerance=1e-6,
        seed=112,
    )
    result = GeneticAlgorithm(problem, config).run()

    print(f"Best point: {problem.display(result.best.genome)}")
    print(f"Fitness: {result.best.fitness:.4f}")
    print(f"Generations: {result.generations}")
    print(f"Stopped: {result.stop_reason}")
