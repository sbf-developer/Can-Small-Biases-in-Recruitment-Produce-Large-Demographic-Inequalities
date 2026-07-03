"""Sanity checks for recruitment bias study (run before push)."""

from models import (
    bias_points_for_r2,
    four_fifths_ratio,
    pipeline_hire_share,
    MARTELL_PUBLISHED,
)


def test_pipeline_math() -> None:
    share = pipeline_hire_share(0.50, 0.02, 5)
    ratio = four_fifths_ratio(0.50, 0.02, 5)
    assert abs(share - 0.449) < 0.001, share
    assert abs(ratio - 0.815) < 0.001, ratio
    assert four_fifths_ratio(0.50, 0.02, 6) < 0.80
    assert four_fifths_ratio(0.50, 0.03, 5) < 0.80


def test_bias_calibration() -> None:
    assert abs(bias_points_for_r2(0.01) - 2.01) < 0.01
    assert abs(bias_points_for_r2(0.05) - 4.58) < 0.01


def test_published_benchmarks() -> None:
    assert MARTELL_PUBLISHED[0.01][-1] == 35
    assert MARTELL_PUBLISHED[0.05][-1] == 29


if __name__ == "__main__":
    test_pipeline_math()
    test_bias_calibration()
    test_published_benchmarks()
    print("All checks passed.")
