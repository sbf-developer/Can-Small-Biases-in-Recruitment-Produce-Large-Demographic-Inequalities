"""
Core simulation models (no plotting dependencies).

Author: Scott Brodie Forsyth
"""

from __future__ import annotations

import numpy as np

MARTELL_LEVELS = [
    (1, 500),
    (2, 350),
    (3, 200),
    (4, 150),
    (5, 100),
    (6, 75),
    (7, 40),
    (8, 10),
]

# Published % women by level (Martell et al., 1996, Tables 1--2)
MARTELL_PUBLISHED: dict[float, list[float]] = {
    0.01: [53, 50, 48, 48, 46, 43, 39, 35],
    0.05: [58, 52, 47, 43, 39, 38, 31, 29],
}


def bias_points_for_r2(r_squared: float, sd: float = 10.0) -> float:
    if r_squared <= 0:
        return 0.0
    d = 2.0 * np.sqrt(r_squared / (1.0 - r_squared))
    return d * sd


def pipeline_survival(p_base: float, bias: float, n_stages: int) -> tuple[float, float]:
    p_a = p_base**n_stages
    p_b = max(p_base - bias, 0.0) ** n_stages
    return p_a, p_b


def pipeline_hire_share(p_base: float, bias: float, n_stages: int) -> float:
    p_a, p_b = pipeline_survival(p_base, bias, n_stages)
    return p_b / (p_a + p_b) if (p_a + p_b) > 0 else float("nan")


def four_fifths_ratio(p_base: float, bias: float, n_stages: int) -> float:
    p_a, p_b = pipeline_survival(p_base, bias, n_stages)
    return p_b / p_a if p_a > 0 else float("nan")


def martell_single_run(
    r_squared: float,
    attrition: float = 0.15,
    mu: float = 50.0,
    sd: float = 10.0,
    max_cycles: int = 400,
    rng: np.random.Generator | None = None,
) -> list[float]:
    """
    Tournament promotion model following Martell et al. (1996).

    Incumbents retain fixed performance scores (drawn at hire or initialisation).
    Each cycle removes 15% of incumbents at random; vacancies are filled by
    promoting the highest scorer from the level below, with entry-level gaps
    filled from an external 50/50 labour pool.
    """
    if rng is None:
        rng = np.random.default_rng()

    bias = bias_points_for_r2(r_squared, sd)
    pools: list[list[tuple[float, int, bool]]] = []

    for _level, count in MARTELL_LEVELS:
        groups = rng.integers(0, 2, size=count)
        scores = rng.normal(mu, sd, size=count)
        scores[groups == 1] += bias
        pools.append([(float(s), int(g), True) for s, g in zip(scores, groups)])

    n_remaining = sum(len(p) for p in pools)

    def external_hire() -> tuple[float, int, bool]:
        g = int(rng.integers(0, 2))
        s = float(rng.normal(mu, sd))
        if g == 1:
            s += bias
        return s, g, False

    def pop_best(level: int) -> tuple[float, int, bool]:
        pool = pools[level]
        i = max(range(len(pool)), key=lambda k: pool[k][0])
        return pool.pop(i)

    def fill_vacancy(level: int) -> None:
        if level == 0:
            pools[0].append(external_hire())
            return
        if not pools[level - 1]:
            pools[level].append(external_hire())
            return
        promoted = pop_best(level - 1)
        pools[level].append(promoted)
        fill_vacancy(level - 1)

    cycles = 0
    while n_remaining > 0 and cycles < max_cycles:
        cycles += 1
        total = sum(len(p) for p in pools)
        n_remove = max(1, int(np.round(attrition * total)))
        for _ in range(n_remove):
            nonempty = [i for i, p in enumerate(pools) if p]
            level = int(rng.choice(nonempty))
            idx = int(rng.integers(0, len(pools[level])))
            leaver = pools[level].pop(idx)
            if leaver[2]:
                n_remaining -= 1
            fill_vacancy(level)

    return [sum(1 for _, g, _ in pool if g == 0) / len(pool) for pool in pools]


def run_martell_replication(n_runs: int = 80, r2_values: list[float] | None = None) -> dict[float, np.ndarray]:
    if r2_values is None:
        r2_values = [0.0, 0.01, 0.05]
    results: dict[float, np.ndarray] = {}
    for r2 in r2_values:
        runs = [
            martell_single_run(r2, rng=np.random.default_rng(10_000 + int(r2 * 1000) + i))
            for i in range(n_runs)
        ]
        results[r2] = np.array(runs)
    return results


def rank_based_hiring(
    n_per_group: int,
    n_hires: int,
    bias: float,
    mu: float = 0.0,
    sd: float = 1.0,
    rng: np.random.Generator | None = None,
) -> float:
    if rng is None:
        rng = np.random.default_rng()
    scores = np.concatenate(
        [rng.normal(mu, sd, n_per_group) - bias, rng.normal(mu, sd, n_per_group)]
    )
    groups = np.array([0] * n_per_group + [1] * n_per_group)
    return float(np.mean(groups[np.argsort(-scores)[:n_hires]] == 0))
