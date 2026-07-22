"""Example problems included with the blueprint."""

from __future__ import annotations

from dataclasses import dataclass, field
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
LandscapePeak = tuple[float, float, float, float]
LandscapeRidge = tuple[float, float, float, float, float, float]
LandscapeArc = tuple[float, float, float, float, float, float, float]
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
    _arcs: tuple[LandscapeArc, ...] = field(init=False, repr=False)
    _global_center: Point = field(init=False, repr=False)
    _moat_radius: float = field(init=False, repr=False)
    _moat_width: float = field(init=False, repr=False)
    _moat_depth: float = field(init=False, repr=False)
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
        center_margin = 0.18 * span
        global_center = (
            rng.uniform(self.lower_bound + center_margin, self.upper_bound - center_margin),
            rng.uniform(self.lower_bound + center_margin, self.upper_bound - center_margin),
        )
        global_amplitude = rng.uniform(1.30, 1.42)
        peaks: list[LandscapePeak] = [
            (
                *global_center,
                global_amplitude * 1.14,
                rng.uniform(0.038, 0.048) * span,
            )
        ]
        minimum_global_distance = 0.28 * span
        minimum_local_distance = 0.18 * span
        for _ in range(3):
            for _attempt in range(500):
                center = (
                    rng.uniform(
                        self.lower_bound + center_margin,
                        self.upper_bound - center_margin,
                    ),
                    rng.uniform(
                        self.lower_bound + center_margin,
                        self.upper_bound - center_margin,
                    ),
                )
                if math.dist(center, global_center) < minimum_global_distance:
                    continue
                if any(
                    math.dist(center, (peak[0], peak[1])) < minimum_local_distance
                    for peak in peaks[1:]
                ):
                    continue
                peaks.append(
                    (
                        *center,
                        global_amplitude * rng.uniform(0.38, 0.49),
                        rng.uniform(0.075, 0.11) * span,
                    )
                )
                break
            else:  # pragma: no cover - defensive fallback for unusual bounds
                raise RuntimeError("could not place separated landscape peaks")

        ridges: list[LandscapeRidge] = []
        arcs: list[LandscapeArc] = []
        localized_summits: list[LandscapePeak] = []
        for core_x, core_y, _, _ in peaks[1:]:
            base_angle = rng.uniform(-math.pi, math.pi)
            branch_angles = (
                base_angle + rng.uniform(-0.25, 0.25),
                base_angle
                + rng.choice((-1, 1)) * rng.uniform(0.9, 1.45)
                + rng.uniform(-0.15, 0.15),
            )
            for initial_angle in branch_angles:
                for _attempt in range(100):
                    angle = initial_angle + rng.uniform(-0.35, 0.35)
                    bend = rng.uniform(-0.42, 0.42)
                    segment_length = rng.uniform(0.055, 0.085) * span
                    joint = (
                        core_x + math.cos(angle) * segment_length,
                        core_y + math.sin(angle) * segment_length,
                    )
                    tip_angle = angle + bend
                    tip = (
                        joint[0] + math.cos(tip_angle) * segment_length,
                        joint[1] + math.sin(tip_angle) * segment_length,
                    )
                    boundary_margin = 0.05 * span
                    if all(
                        self.lower_bound + boundary_margin
                        <= coordinate
                        <= self.upper_bound - boundary_margin
                        for coordinate in tip
                    ):
                        break
                else:  # pragma: no cover - cores have ample inward directions
                    continue

                across_width = rng.uniform(0.022, 0.038) * span
                first_center = ((core_x + joint[0]) / 2, (core_y + joint[1]) / 2)
                second_center = ((joint[0] + tip[0]) / 2, (joint[1] + tip[1]) / 2)
                ridges.extend(
                    (
                        (
                            *first_center,
                            global_amplitude * rng.uniform(0.06, 0.10),
                            segment_length * rng.uniform(0.68, 0.86),
                            across_width,
                            angle,
                        ),
                        (
                            *second_center,
                            global_amplitude * rng.uniform(0.05, 0.09),
                            segment_length * rng.uniform(0.68, 0.86),
                            across_width * rng.uniform(0.82, 1.08),
                            tip_angle,
                        ),
                    )
                )
                localized_summits.append(
                    (
                        *joint,
                        global_amplitude * rng.uniform(0.07, 0.11),
                        rng.uniform(0.022, 0.033) * span,
                    )
                )
                localized_summits.append(
                    (
                        *tip,
                        global_amplitude * rng.uniform(0.11, 0.17),
                        rng.uniform(0.022, 0.035) * span,
                    )
                )

            # A partial ring around each secondary mountain makes a broad,
            # curved shelf. These shelves are easy to discover and climb, but
            # lead to convincing local maxima rather than the true summit.
            arcs.append(
                (
                    core_x,
                    core_y,
                    rng.uniform(0.075, 0.115) * span,
                    rng.uniform(0.018, 0.028) * span,
                    rng.uniform(-math.pi, math.pi),
                    rng.uniform(0.65, 1.05),
                    global_amplitude * rng.uniform(0.06, 0.10),
                )
            )
        global_pedestal: LandscapePeak = (
            *global_center,
            global_amplitude * rng.uniform(0.08, 0.10),
            rng.uniform(0.095, 0.125) * span,
        )
        object.__setattr__(
            self,
            "_peaks",
            tuple(peaks + [global_pedestal] + localized_summits),
        )
        object.__setattr__(self, "_ridges", tuple(ridges))
        object.__setattr__(self, "_arcs", tuple(arcs))
        object.__setattr__(self, "_global_center", global_center)
        object.__setattr__(self, "_moat_radius", rng.uniform(0.10, 0.13) * span)
        object.__setattr__(self, "_moat_width", rng.uniform(0.02, 0.029) * span)
        object.__setattr__(
            self,
            "_moat_depth",
            global_amplitude * rng.uniform(0.17, 0.23),
        )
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
                -0.5
                * (
                    (along / along_width) ** 2
                    + (across / across_width) ** 2
                )
            )
        for (
            center_x,
            center_y,
            radius,
            radial_width,
            angle_center,
            angular_width,
            amplitude,
        ) in self._arcs:
            delta_x = x - center_x
            delta_y = y - center_y
            radial_delta = math.hypot(delta_x, delta_y) - radius
            angle = math.atan2(delta_y, delta_x)
            angular_delta = math.atan2(
                math.sin(angle - angle_center),
                math.cos(angle - angle_center),
            )
            height += amplitude * math.exp(
                -0.5
                * (
                    (radial_delta / radial_width) ** 2
                    + (angular_delta / angular_width) ** 2
                )
            )
        global_distance = math.dist((x, y), self._global_center)
        height -= self._moat_depth * math.exp(
            -0.5 * ((global_distance - self._moat_radius) / self._moat_width) ** 2
        )
        height += 0.035 * math.sin(
            self._ripple_x * normalized_x + self._ripple_phase_x
        ) * math.cos(self._ripple_y * normalized_y + self._ripple_phase_y)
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
        for center_x, center_y, radius, _, angle, angular_width, _ in self._arcs:
            starts.extend(
                (
                    center_x + radius * math.cos(angle + offset * angular_width),
                    center_y + radius * math.sin(angle + offset * angular_width),
                )
                for offset in (-0.65, 0.0, 0.65)
            )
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
