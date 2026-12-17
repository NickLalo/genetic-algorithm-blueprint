"""Example problems included with the blueprint."""

from __future__ import annotations

import math
import random
import string
from dataclasses import dataclass, field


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
LandscapePeak = tuple[float, float, float, float]
LandscapeRidge = tuple[float, float, float, float, float, float]
LANDSCAPE_TERRAIN_SEED_SALT = 0x9E3779B97F4A7C15


@dataclass(frozen=True, slots=True)
class LandscapeProblem:
    """Find the highest peak in a seeded, deliberately deceptive landscape."""

    lower_bound: float = -6.0
    upper_bound: float = 6.0
    mutation_scale: float = 0.55
    goal_tolerance_percent: float = 0.5
    seed: int = 112
    _peaks: tuple[LandscapePeak, ...] = field(init=False, repr=False)
    _ridges: tuple[LandscapeRidge, ...] = field(init=False, repr=False)
    _saddles: tuple[LandscapePeak, ...] = field(init=False, repr=False)
    _ridge_nodes: tuple[Point, ...] = field(init=False, repr=False)
    _false_peak_centers: tuple[Point, ...] = field(init=False, repr=False)
    _global_center: Point = field(init=False, repr=False)
    _ripple_x: float = field(init=False, repr=False)
    _ripple_y: float = field(init=False, repr=False)
    _ripple_phase_x: float = field(init=False, repr=False)
    _ripple_phase_y: float = field(init=False, repr=False)
    _reference_peak: Point | None = field(
        init=False, default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.lower_bound >= self.upper_bound:
            raise ValueError("lower_bound must be less than upper_bound")
        if self.mutation_scale <= 0:
            raise ValueError("mutation_scale must be positive")
        if not 0 <= self.goal_tolerance_percent < 100:
            raise ValueError("goal_tolerance_percent must be between 0 and 100")

        # One user-facing seed controls both systems, while the salt keeps the
        # terrain parameters independent from the algorithm's random stream.
        rng = random.Random(self.seed ^ LANDSCAPE_TERRAIN_SEED_SALT)
        span = self.upper_bound - self.lower_bound
        domain_center = (self.lower_bound + self.upper_bound) / 2
        ridge_angle = rng.uniform(-math.pi, math.pi)
        forward = (math.cos(ridge_angle), math.sin(ridge_angle))
        sideways = (-forward[1], forward[0])
        ridge_center = (
            domain_center
            + rng.uniform(-0.035, 0.035) * span * forward[0]
            + rng.uniform(-0.025, 0.025) * span * sideways[0],
            domain_center
            + rng.uniform(-0.035, 0.035) * span * forward[1]
            + rng.uniform(-0.025, 0.025) * span * sideways[1],
        )
        peak_count = rng.randint(3, 6)
        node_count = 2 * peak_count - 1
        longitudinal_positions = tuple(
            -0.34 + index * 0.68 / (node_count - 1) for index in range(node_count)
        )
        bend_phase = rng.uniform(-math.pi, math.pi)
        bend_amplitude = rng.uniform(0.08, 0.12) * span
        bend_step = rng.uniform(1.35, 1.75) * math.pi / (node_count - 1)
        ridge_node_list: list[Point] = []
        for index, position in enumerate(longitudinal_positions):
            sideways_offset = (
                bend_amplitude * math.sin(bend_phase + index * bend_step)
                + rng.uniform(-0.008, 0.008) * span
            )
            ridge_node_list.append(
                (
                    ridge_center[0]
                    + position * span * forward[0]
                    + sideways_offset * sideways[0],
                    ridge_center[1]
                    + position * span * forward[1]
                    + sideways_offset * sideways[1],
                )
            )
        ridge_nodes = tuple(ridge_node_list)

        global_amplitude = rng.uniform(1.30, 1.42)
        peak_node_indices = tuple(range(0, node_count, 2))
        global_node_index = rng.choice(peak_node_indices[1:-1])
        global_center = ridge_nodes[global_node_index]
        false_peak_centers = tuple(
            ridge_nodes[index]
            for index in peak_node_indices
            if index != global_node_index
        )
        peaks: tuple[LandscapePeak, ...] = tuple(
            [
                (
                    *global_center,
                    global_amplitude * rng.uniform(1.04, 1.13),
                    rng.uniform(0.028, 0.035) * span,
                )
            ]
            + [
                (
                    *center,
                    global_amplitude * rng.uniform(0.48, 0.64),
                    rng.uniform(0.045, 0.062) * span,
                )
                for center in false_peak_centers
            ]
        )

        ridges: list[LandscapeRidge] = []
        segment_phase = rng.uniform(-math.pi, math.pi)
        for index in range(len(ridge_nodes) - 1):
            start = ridge_nodes[index]
            end = ridge_nodes[index + 1]
            delta_x = end[0] - start[0]
            delta_y = end[1] - start[1]
            segment_length = math.hypot(delta_x, delta_y)
            segment_amplitude = (
                0.32
                + 0.065 * math.sin(segment_phase + index * 1.05)
                + rng.uniform(-0.02, 0.02)
            )
            ridges.append(
                (
                    (start[0] + end[0]) / 2,
                    (start[1] + end[1]) / 2,
                    global_amplitude * segment_amplitude,
                    segment_length * rng.uniform(0.95, 1.15),
                    rng.uniform(0.045, 0.06) * span,
                    math.atan2(delta_y, delta_x),
                )
            )

        saddles: tuple[LandscapePeak, ...] = tuple(
            (
                *ridge_nodes[index],
                global_amplitude * rng.uniform(0.15, 0.23),
                rng.uniform(0.034, 0.047) * span,
            )
            for index in range(1, node_count, 2)
        )
        object.__setattr__(self, "_peaks", peaks)
        object.__setattr__(self, "_ridges", tuple(ridges))
        object.__setattr__(self, "_saddles", saddles)
        object.__setattr__(self, "_ridge_nodes", ridge_nodes)
        object.__setattr__(self, "_false_peak_centers", false_peak_centers)
        object.__setattr__(self, "_global_center", global_center)
        object.__setattr__(self, "_ripple_x", rng.uniform(1.8, 2.6))
        object.__setattr__(self, "_ripple_y", rng.uniform(1.5, 2.3))
        object.__setattr__(self, "_ripple_phase_x", rng.uniform(-math.pi, math.pi))
        object.__setattr__(self, "_ripple_phase_y", rng.uniform(-math.pi, math.pi))

    @property
    def name(self) -> str:
        return "3D peak finder"

    @property
    def reference_peak_fitness(self) -> float:
        """Numerically verified maximum for this seeded landscape."""
        return self.fitness(self.reference_peak)

    @property
    def reference_peak(self) -> Point:
        """Return a high-precision numerical maximum for this seeded landscape."""
        if self._reference_peak is None:
            object.__setattr__(self, "_reference_peak", self._find_reference_peak())
        if self._reference_peak is None:  # pragma: no cover - narrows the type
            raise RuntimeError("reference peak calculation failed")
        return self._reference_peak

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
        span = self.upper_bound - self.lower_bound
        domain_center = (self.lower_bound + self.upper_bound) / 2
        normalized_x = (x - domain_center) * 10 / span
        normalized_y = (y - domain_center) * 10 / span
        height = -0.035 * math.hypot(normalized_x, normalized_y)
        for center_x, center_y, amplitude, width in self._peaks:
            distance = (x - center_x) ** 2 + (y - center_y) ** 2
            height += amplitude * math.exp(-distance / (2 * width**2))
        for (
            center_x,
            center_y,
            amplitude,
            along_width,
            across_width,
            angle,
        ) in self._ridges:
            delta_x = x - center_x
            delta_y = y - center_y
            along = math.cos(angle) * delta_x + math.sin(angle) * delta_y
            across = -math.sin(angle) * delta_x + math.cos(angle) * delta_y
            height += amplitude * math.exp(
                -0.5 * ((along / along_width) ** 2 + (across / across_width) ** 2)
            )
        for center_x, center_y, depth, width in self._saddles:
            distance = (x - center_x) ** 2 + (y - center_y) ** 2
            height -= depth * math.exp(-distance / (2 * width**2))
        height += (
            0.035
            * math.sin(self._ripple_x * normalized_x + self._ripple_phase_x)
            * math.cos(self._ripple_y * normalized_y + self._ripple_phase_y)
        )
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

    def _find_reference_peak(self) -> Point:
        span = self.upper_bound - self.lower_bound
        grid_steps = 12
        grid_points = [
            (
                self.lower_bound + x_index * span / grid_steps,
                self.lower_bound + y_index * span / grid_steps,
            )
            for x_index in range(grid_steps + 1)
            for y_index in range(grid_steps + 1)
        ]
        grid_points.sort(key=self.fitness, reverse=True)
        starts = [(peak[0], peak[1]) for peak in self._peaks]
        starts.extend((ridge[0], ridge[1]) for ridge in self._ridges)
        starts.extend(grid_points[:12])
        candidates = [self._refine_peak(start) for start in starts]
        return max(candidates, key=self.fitness)

    def _refine_peak(self, start: Point) -> Point:
        point = self._clamp(start)
        step = (self.upper_bound - self.lower_bound) / 10
        while step > 1e-8:
            candidates = [
                self._clamp((point[0] + x_step * step, point[1] + y_step * step))
                for x_step in (-1, 0, 1)
                for y_step in (-1, 0, 1)
            ]
            best = max(candidates, key=self.fitness)
            if self.fitness(best) > self.fitness(point):
                point = best
            else:
                step /= 2
        return point
