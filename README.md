# Genetic Algorithm Blueprint

A small genetic algorithm you can watch, tune, and reuse. The project keeps the
original evolution strategy—survivors, crossover, mutation, and random
newcomers—but separates it from the problem being solved.

The included demos evolve a phrase and search for the highest point on a
seed-generated 3D landscape with curved mountain spurs, crescent shelves, a
moated summit, and clusters of tempting false peaks. Reusing a seed reproduces
both the terrain and the evolutionary run.

## Run it

Start the UI with:

```bash
./run.sh
```

The script checks for `uv`, installs the locked environment, and starts
Streamlit. It prints the local address without opening a browser automatically.
Click `Run Genetic Algorithm` for the guided phrase demo, or open `Configure
run` to choose a problem and adjust the generation mix. You can play, pause,
step through, or scrub across the saved history and show the whole population
or only the top performers.

Press `Ctrl+C` in the terminal when you want to stop it.

For a quick terminal run:

```bash
uv run ga-blueprint phrase --target "Hello world"
uv run ga-blueprint landscape
```

## Use the engine

```python
from ga_blueprint import EvolutionConfig, GeneticAlgorithm, PhraseProblem

problem = PhraseProblem("Hello world")
config = EvolutionConfig(
    population_size=150,
    target_fitness=problem.maximum_fitness,
    seed=112,
)
result = GeneticAlgorithm(problem, config).run()

print(result.best.genome, result.best.fitness)
```

To solve a different problem, define how to create, score, cross, mutate, and
display one genome. `PhraseProblem` and `LandscapeProblem` are short examples of
that interface. `examples/` contains complete runs.

## Project map

- `src/ga_blueprint/core.py` — reusable evolution loop and run history
- `src/ga_blueprint/problems.py` — phrase and 3D landscape examples
- `app.py` — Streamlit UI and Plotly visualizations
- `src/ga_blueprint/guide.py` — plain-language guide to the algorithm and controls
- `build_guidelines/` — the UI style and visual explanation contract
- `genetic_algorithm_blueprint.py` — compatibility entry point for the original script
- `genetic_evolution_inception.py` — optional local parameter search
- `tests/` — behavior, repeatability, and population-size checks

MLflow is intentionally not part of the default setup. The local search is
enough for small experiments; tracking can be added later if runs need to be
compared across machines or over time.

Run the test suite with `uv run pytest`.
