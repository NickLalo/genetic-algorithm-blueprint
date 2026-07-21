"""Optimize a point on the included multimodal landscape."""

from ga_blueprint import EvolutionConfig, GeneticAlgorithm, LandscapeProblem


problem = LandscapeProblem()
config = EvolutionConfig(max_generations=150, stagnation_limit=60, seed=112)
result = GeneticAlgorithm(problem, config).run()

print(problem.display(result.best.genome))
print(f"fitness: {result.best.fitness:.4f}")
print(f"generations: {result.generations} ({result.stop_reason})")
