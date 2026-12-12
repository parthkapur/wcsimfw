import pytest
import torch

from wcsimfw import formats, match


def sure(t):
    """Team i always beats team j > i."""
    up = torch.triu(torch.ones(t, t, dtype=torch.float64), 1)
    wdl = torch.stack([up, torch.zeros_like(up), up.T], -1)
    return wdl, up


def test_best_side_always_wins_when_results_are_sure():
    g = torch.Generator().manual_seed(0)
    wdl, adv = sure(16)
    every = torch.arange(16)[None].expand(50, -1)
    champ, games = formats.knockout(adv, every, g, best_of=3)
    assert (champ == 0).all() and games == 15 * 2  # every tie ends 2-0
    assert (formats.league(wdl, every, g)[:, 0] == 0).all()
    table, pts = formats.groups(wdl, torch.arange(16).reshape(4, 4), 50, g)
    winners = formats.seeds(table, pts, 1)  # the four pot-1 sides, 9 points each
    assert (winners.sort(-1)[0] == torch.arange(4)).all() and pts[..., 0].round().eq(9).all()


def test_coin_tie_series_length_and_study_rows():
    g = torch.Generator().manual_seed(1)
    half = torch.full((2, 2), 0.5, dtype=torch.float64)
    _, games = formats.knockout(half, torch.tensor([[0, 1]] * 20_000), g, best_of=3)
    assert games == pytest.approx(2.5, abs=0.02)  # 2 + P(1-1 after two)
    rate = match.pair_rates(torch.linspace(2000, 1500, 48, dtype=torch.float64))
    rows = formats.study(rate, n=500)
    assert len(rows) == 13 and rows[-1]["matches"] == 1128
    assert all(r["p_best"] > 1 / 48 for r in rows)


def test_lever_ends():
    from wcsimfw.tournament import Tournament

    t = Tournament.load()
    rate = match.pair_rates(torch.linspace(2100, 1500, 48, dtype=torch.float64))
    flat = formats.lever(t, rate, spread=0.0, n=2000)
    assert flat["better_side_points"] == 0.5 and flat["contenders"] > 40  # all sides equal
    base = formats.lever(t, rate, n=2000)
    long = formats.lever(t, rate, k=16, n=2000)
    assert long["better_side_points"] > base["better_side_points"]
    assert long["contenders"] < base["contenders"]  # more goals: the better side wins more
