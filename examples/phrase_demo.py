"""Small code-first example using the reusable engine."""

from ga_blueprint import EvolutionConfig, GeneticAlgorithm, PhraseProblem


problem = PhraseProblem("Hello world")
config = EvolutionConfig(
    population_size=150,
    max_generations=300,
    stagnation_limit=100,
    target_fitness=problem.maximum_fitness,
    seed=112,
)
result = GeneticAlgorithm(problem, config).run()

print(problem.display(result.best.genome))
print(f"fitness: {result.best.fitness:.0f}/{problem.maximum_fitness:.0f}")
print(f"generations: {result.generations} ({result.stop_reason})")
