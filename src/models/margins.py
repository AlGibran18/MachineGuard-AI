"""Shared checks that additive contributions reproduce a classifier margin and score."""

from collections.abc import Iterable

import numpy as np
from scipy.special import expit


MARGIN_RTOL = 1e-6
MARGIN_ATOL = 2e-5
PROBABILITY_ATOL = 1e-6


def reconstructs_margin(base: float, contributions: Iterable[float], margin: float) -> bool:
    total = base + sum(contributions)
    return bool(np.isfinite([total, margin]).all() and np.isclose(total, margin, rtol=MARGIN_RTOL, atol=MARGIN_ATOL))


def matches_score(margin: float, probability: float) -> bool:
    return bool(np.isclose(expit(margin), probability, rtol=0, atol=PROBABILITY_ATOL))
