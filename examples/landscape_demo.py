"""Optimize a point on the included multimodal landscape."""

from ga_blueprint import EvolutionConfig, GeneticAlgorithm, LandscapeProblem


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

print(problem.display(result.best.genome))
print(f"fitness: {result.best.fitness:.4f}")
print(f"generations: {result.generations} ({result.stop_reason})")
