# Genetic Algorithm Blueprint

Watch a population of random strings evolve to spell **Genetic Algorithm**, or
follow a population of points as it searches a mountain ridge for the highest
peak. Both demos use the same [Python engine](src/ga_blueprint/core.py). The
Streamlit app lets you pause at any generation and inspect how each member got
there.

![Phrase demo showing the evolving strings, their origins, and the fitness chart](artifacts/genetic-algorithm-blueprint-demo.gif)

## Run the app

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run
these commands in a terminal.

```sh
git clone https://github.com/NickLalo/genetic-algorithm-blueprint.git
cd genetic-algorithm-blueprint
uv sync --locked
uv run streamlit run app.py
```

Open [localhost:8501](http://localhost:8501) and select **Run Genetic Algorithm**.
On macOS, Linux, or WSL, you can also run `./run.sh` from the project directory
to install dependencies and start the app. Press Ctrl+C in the terminal to stop it.

## Try the two demos

| Demo | What earns a higher score | When the target is reached |
| --- | --- | --- |
| **Phrase** | Each character in the correct position adds one point. | Every character matches, including spaces and capitalization. |
| **3D landscape** | Higher elevations earn more points. | The best point is within 0.5% of the reference peak's height. |

In **Phrase**, pause the playback and step forward one generation. Underlines
show which letters match. The labels show whether a string survived unchanged,
came from crossover or mutation, or joined as a random newcomer.

In **3D landscape**, compare the full ridge with the close-up of the current
leader. The tallest peak can be several summits away. Open **Configure run** and
reuse the same seed to compare different strategies on the same terrain.

### Change how the population evolves

The four percentages in **Configure run** must add up to 100%. These are the
app's starting settings.

| Demo | Population | Survivors | Crossover | Mutation | Newcomers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phrase | 120 | 25% | 15% | 50% | 10% |
| 3D landscape | 30 | 20% | 20% | 30% | 30% |

Try moving 10 percentage points from mutation to survival. Keep the seed fixed
and compare the best and average fitness curves. Double-click a slider to
restore its default.

## Run from the terminal

```sh
uv run ga-blueprint phrase --target "Hello world" --seed 112
uv run ga-blueprint landscape --seed 112
```

The CLI uses the engine's defaults. Use `uv run ga-blueprint --help` to see the
available options. The [phrase](examples/phrase_demo.py) and
[landscape](examples/landscape_demo.py) examples show how to customize a run
in Python.

## Use the engine in Python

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
print(result.generations, result.stop_reason)
```

Each entry in `result.history` records the population, fitness scores, and how
each member was created. To add your own problem, implement the
[`Problem` interface](src/ga_blueprint/core.py) using the
[two built-in problems](src/ga_blueprint/problems.py) as examples.

## Development

```sh
uv run pytest
uvx ruff check .
```
