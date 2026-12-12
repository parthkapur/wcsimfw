import math

import torch

from wcsimfw import validate

Y = torch.tensor([1.0, 3.0, 5.0, 7.0, 9.0, 11.0])
CUP = ["a", "a", "b", "b", "c", "c"]


def fit(mask):
    return Y[mask].mean()


def score(mean, mask):
    return Y[mask] - mean


def test_leave_one_out_never_sees_the_scored_group():
    s = validate.held_out(CUP, fit, score)
    assert s.tolist() == [1 - 8, 3 - 8, 5 - 6, 7 - 6, 9 - 4, 11 - 4]


def test_prequential_uses_only_earlier_groups():
    s = validate.held_out(CUP, fit, score, prequential=True)
    assert all(math.isnan(x) for x in s[:2]) and s[2:].tolist() == [3, 5, 5, 7]
    only = validate.held_out(CUP, fit, score, train=torch.tensor([True] * 4 + [False] * 2),
                             only=["c"])
    assert only[4:].tolist() == [5, 7] and only[:4].isnan().all()
