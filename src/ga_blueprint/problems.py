"""Example problems included with the blueprint."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import string


@dataclass(frozen=True, slots=True)
class PhraseProblem:
    """Evolve a fixed-length character sequence toward a target phrase."""

    target: str = "Genetic Algorithm"
    alphabet: str = f"{string.ascii_lowercase} {string.ascii_uppercase}"

    def __post_init__(self) -> None:
        if not self.target:
            raise ValueError("target cannot be empty")
        missing = "".join(
            dict.fromkeys(
                character for character in self.target if character not in self.alphabet
            )
        )
        if missing:
            object.__setattr__(self, "alphabet", self.alphabet + missing)

    @property
    def name(self) -> str:
        return "Phrase evolution"

    @property
    def maximum_fitness(self) -> float:
        return float(len(self.target))

    def create_genome(self, rng: random.Random) -> str:
        return "".join(rng.choice(self.alphabet) for _ in self.target)

    def fitness(self, genome: str) -> float:
        return float(
            sum(actual == expected for actual, expected in zip(genome, self.target))
        )

    def crossover(self, parent_a: str, parent_b: str, rng: random.Random) -> str:
        start = rng.randrange(len(self.target))
        end = rng.randrange(len(self.target))
        if start > end:
            start, end = end, start
        if start == end:
            end = start + 1
        return f"{parent_a[:start]}{parent_b[start:end]}{parent_a[end:]}"

    def mutate(self, genome: str, rng: random.Random) -> str:
        index = rng.randrange(len(genome))
        replacements = self.alphabet.replace(genome[index], "")
        if not replacements:
            return genome
        replacement = rng.choice(replacements)
        return f"{genome[:index]}{replacement}{genome[index + 1 :]}"

    def display(self, genome: str) -> str:
        return genome


Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class LandscapeProblem:
    """Find the highest peak in a deliberately deceptive 3D landscape."""

    lower_bound: float = -5.0
    upper_bound: float = 5.0
    mutation_scale: float = 0.55
    goal_tolerance_percent: float = 0.5

    def __post_init__(self) -> None:
        if self.lower_bound >= self.upper_bound:
            raise ValueError("lower_bound must be less than upper_bound")
        if self.mutation_scale <= 0:
            raise ValueError("mutation_scale must be positive")
        if not 0 <= self.goal_tolerance_percent < 100:
            raise ValueError("goal_tolerance_percent must be between 0 and 100")

    @property
    def name(self) -> str:
        return "3D peak finder"

    @property
    def reference_peak_fitness(self) -> float:
        """Numerically verified peak of the unconstrained benchmark landscape."""
        return self.fitness((2.63766655, 2.14350758))

    @property
    def goal_fitness(self) -> float:
        """Fitness accepted as reaching the peak for this visual demonstration."""
        return self.reference_peak_fitness * (1 - self.goal_tolerance_percent / 100)

    def create_genome(self, rng: random.Random) -> Point:
        return (
            rng.uniform(self.lower_bound, self.upper_bound),
            rng.uniform(self.lower_bound, self.upper_bound),
        )

    def fitness(self, genome: Point) -> float:
        x, y = genome
        # One narrow global peak and several attractive local peaks make the
        # random-newcomer part of the original strategy useful.
        peaks = (
            (2.65, 2.15, 1.35, 0.46),
            (-2.45, -1.75, 1.02, 1.05),
            (-1.65, 2.75, 0.82, 0.78),
            (2.60, -2.85, 0.68, 1.15),
        )
        height = -0.035 * math.sqrt(x * x + y * y)
        for center_x, center_y, amplitude, width in peaks:
            distance = (x - center_x) ** 2 + (y - center_y) ** 2
            height += amplitude * math.exp(-distance / (2 * width**2))
        height += 0.035 * math.sin(2.2 * x) * math.cos(1.8 * y)
        return height

    def crossover(self, parent_a: Point, parent_b: Point, rng: random.Random) -> Point:
        blend = rng.random()
        child = (
            blend * parent_a[0] + (1 - blend) * parent_b[0],
            blend * parent_a[1] + (1 - blend) * parent_b[1],
        )
        return self._clamp(child)

    def mutate(self, genome: Point, rng: random.Random) -> Point:
        x, y = genome
        if rng.random() < 0.5:
            x += rng.gauss(0, self.mutation_scale)
        else:
            y += rng.gauss(0, self.mutation_scale)
        return self._clamp((x, y))

    def display(self, genome: Point) -> str:
        return f"x={genome[0]:.3f}, y={genome[1]:.3f}"

    def _clamp(self, genome: Point) -> Point:
        return (
            min(self.upper_bound, max(self.lower_bound, genome[0])),
            min(self.upper_bound, max(self.lower_bound, genome[1])),
        )
