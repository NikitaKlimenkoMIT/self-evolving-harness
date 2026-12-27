import numpy as np
import pytest

from self_evolving_harness.scoring import Usage, score, thickness_loss

FREE = Usage(0, 0, 0, 0, 0, 0, 0, 0)


def test_loss_shape():
    assert thickness_loss(np.array([0, 0.5, 1, 2, 5])) == pytest.approx([1, 1, 0, 1, 1])


def test_perfect_free_coat_scores_one():
    assert score(np.full(10, 150.0), np.ones(10), FREE)["total"] == 1


def test_quality_is_area_weighted():
    s = score(np.array([150.0, 0.0]), np.array([3.0, 1.0]), FREE)
    assert s["quality"] == 0.75


def test_time_and_waste_lower_the_score():
    film, area = np.full(10, 150.0), np.ones(10)
    base = score(film, area, FREE)["total"]
    assert score(film, area, Usage(100, 0, 0, 0, 0, 0, 0, 0))["total"] < base
    assert score(film, area, Usage(0, 0, 0, 0, 0, 0, 900, 0))["total"] < base
