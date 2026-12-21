"""Catalog of 30 edge-case failure-inducing algorithm stress benchmark problems."""

from benchmarks.catalog.ds_and_math import PROBLEMS as DS_AND_MATH_PROBLEMS
from benchmarks.catalog.graphs_and_dp import PROBLEMS as GRAPHS_AND_DP_PROBLEMS
from benchmarks.catalog.intervals_and_parsing import PROBLEMS as INTERVALS_AND_PARSING_PROBLEMS

ALL_PROBLEMS = [
    *INTERVALS_AND_PARSING_PROBLEMS,
    *GRAPHS_AND_DP_PROBLEMS,
    *DS_AND_MATH_PROBLEMS,
]

__all__ = ["ALL_PROBLEMS"]
