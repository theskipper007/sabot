"""The mutant catalogue: config-level defects, each a pure function SystemConfig -> SystemConfig."""
from .mutants import BY_ID, CATALOGUE, Mutant, MutantNotApplied

__all__ = ["BY_ID", "CATALOGUE", "Mutant", "MutantNotApplied"]
