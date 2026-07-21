"""Reusable building blocks for the genetic algorithm blueprint."""

from .core import (
    EvolutionConfig,
    EvolutionResult,
    GenerationSnapshot,
    GeneticAlgorithm,
    Individual,
    Problem,
    allocate_counts,
)
from .problems import LandscapeProblem, PhraseProblem

__all__ = [
    "EvolutionConfig",
    "EvolutionResult",
    "GenerationSnapshot",
    "GeneticAlgorithm",
    "Individual",
    "LandscapeProblem",
    "PhraseProblem",
    "Problem",
    "allocate_counts",
]
