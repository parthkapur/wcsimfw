"""Formats: the same field of teams played as other competitions.

Football sentence: a cup of 31 knockout ties and a league of 1,128 matches crown the best side
at very different rates; play one field in many formats and count how often the best side wins
and how many matches it took.
Pipeline place: tournament (match -> tournament -> evaluation), next to `tournament`, which plays
the real format. Inputs are goal rates [T, T] of any match model (row team against column team).
Numbers: nothing is fitted. Ranking is by points only (3 for a win, 1 for a draw), ties broken at
random; groups are drawn one team per pot, pots by strength; knockout seeds: group winners, then
runners-up, then best thirds, best seed meets the last.

- `field`: teams ordered best first, with their win/draw/loss [T, T, 3] and P(go through a
  knockout tie) [T, T] (`match.pairs`, neutral ground).
- `groups`, `seeds`, `knockout`, `league`, `random_rounds`: the parts of a format, `n`
  competitions at once.
- `study`: a 48-team field in 13 formats (`STUDY`), each row: matches, P(best side wins),
  P(a top-4 side wins), contenders (2^entropy of the winner), mean rank of the winner. A knockout
  of best-of-n ties counts the matches played, so its count is a mean.

Usage: python -m wcsimfw.formats CONFIG.toml [N]   (the field of a run config at kickoff)
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import torch
from torch import Tensor

from wcsimfw import determinism as det
from wcsimfw import match


def field(rate: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """(order, wdl [T, T, 3], adv [T, T]) of goal rates [T, T], teams sorted best first: by
    mean log rate scored minus conceded."""
    log = rate.log()
    order = (log - log.mT).mean(1).argsort(descending=True)
    rate = rate[order][:, order]
    full, adv = match.pairs(rate)
    return order, match.outcome(full), adv


def _points(wdl: Tensor, a: Tensor, b: Tensor, g: torch.Generator) -> tuple[Tensor, Tensor]:
    """Points of a and of b (same shape) from one match each."""
    p = wdl[a, b]
    u = torch.rand(a.shape, generator=g, dtype=torch.float64)
    w, d = u < p[..., 0], u >= 1 - p[..., 1]
    return (3.0 * w + 1.0 * d).double(), (3.0 - 3.0 * w - 2.0 * d).double()


def _table(wdl: Tensor, team: Tensor, g: torch.Generator, rounds: int) -> Tensor:
    """Points [..., m] of an all-play-all among team [..., m], plus a tiny random tiebreak."""
    m = team.shape[-1]
    pts = torch.rand(team.shape, generator=g, dtype=torch.float64) * 1e-3
    for _ in range(rounds):
        for i in range(m):
            for j in range(i + 1, m):
                a, b = _points(wdl, team[..., i], team[..., j], g)
                pts[..., i] += a
                pts[..., j] += b
    return pts


def groups(wdl: Tensor, pots: Tensor, n: int, g: torch.Generator, rounds: int = 1
           ) -> tuple[Tensor, Tensor]:
    """([n, G, k] teams in table order, their points); `pots` [k, G] team indices, one drawn
    into each group."""
    k, ng = pots.shape
    draw = torch.rand(n, k, ng, generator=g).argsort(-1)
    team = pots[None].expand(n, -1, -1).gather(-1, draw).transpose(1, 2)
    pts = _table(wdl, team, g, rounds)
    o = pts.argsort(-1, descending=True)
    return team.gather(-1, o), pts.gather(-1, o)


def seeds(table: Tensor, pts: Tensor, through: int, thirds: int = 0) -> Tensor:
    """[n, entrants] knockout entrants from `groups`: winners first (best points first), then
    runners-up, ..., then the best `thirds` of the next place."""
    parts = [table[..., r].gather(-1, pts[..., r].argsort(-1, descending=True))
             for r in range(through)]
    if thirds:
        o = pts[..., through].argsort(-1, descending=True)[:, :thirds]
        parts.append(table[..., through].gather(-1, o))
    return torch.cat(parts, -1)


def knockout(adv: Tensor, entrants: Tensor, g: torch.Generator, best_of: int = 1
             ) -> tuple[Tensor, float]:
    """(winner [n], mean matches played) of a bracket; entrants [n, 2^r] best seed first (1 meets
    the last, ...). Each tie is a best-of-n series of knockout matches."""
    m = entrants.shape[1]
    seed = torch.tensor([0])
    while len(seed) < m:
        seed = torch.stack([seed, 2 * len(seed) - 1 - seed], -1).flatten()
    t, need, games = entrants[:, seed], best_of // 2 + 1, 0
    while t.shape[1] > 1:
        a, b = t[:, ::2], t[:, 1::2]
        p = adv[a, b]
        wa = torch.zeros_like(p)
        wb = torch.zeros_like(p)
        for _ in range(best_of):
            live = (wa < need) & (wb < need)
            u = torch.rand(p.shape, generator=g, dtype=torch.float64) < p
            wa, wb = wa + (u & live), wb + (~u & live)
            games += live.sum().item()
        t = torch.where(wa == need, a, b)
    return t[:, 0], games / len(t)


def league(wdl: Tensor, team: Tensor, g: torch.Generator, rounds: int = 1) -> Tensor:
    """Table order [n, m] of an all-play-all (`rounds` times) among team [n, m]."""
    return team.gather(-1, _table(wdl, team, g, rounds).argsort(-1, descending=True))


def random_rounds(wdl: Tensor, n: int, r: int, g: torch.Generator) -> Tensor:
    """Table order [n, T] after r rounds of random pairings of the whole field (T even)."""
    m = wdl.shape[0]
    pts = torch.rand(n, m, generator=g, dtype=torch.float64) * 1e-3
    for _ in range(r):
        p = torch.rand(n, m, generator=g).argsort(-1)
        a, b = p[:, ::2], p[:, 1::2]
        x, y = _points(wdl, a, b, g)
        pts.scatter_add_(1, a, x)
        pts.scatter_add_(1, b, y)
    return pts.argsort(-1, descending=True)


def _summary(name: str, matches: float, champion: Tensor) -> dict:
    p = torch.bincount(champion, minlength=48).double() / len(champion)
    return {"format": name, "matches": matches, "p_best": p[0].item(),
            "p_top4": p[:4].sum().item(), "contenders": det.contenders(p).item(),
            "mean_rank": (p * torch.arange(1, len(p) + 1)).sum().item()}


def study(rate: Tensor, n: int = 20_000, seed: int = 0) -> list[dict]:
    """A 48-team field (goal rates [48, 48]) in the 13 formats; one row per format."""
    _, wdl, adv = field(rate)
    if len(wdl) != 48:
        raise ValueError("study needs a field of 48 teams")
    g = torch.Generator().manual_seed(seed)
    pot = torch.arange(48)
    every = pot[None].expand(n, -1)
    out = []

    def cup(name, played, entrants, best_of=1):
        champ, games = knockout(adv, entrants, g, best_of)
        out.append(_summary(name, played + games, champ))

    cup("knockout only, best 32", 0, every[:, :32])
    cup("8 groups of 4, top 2", 48, seeds(*groups(wdl, pot[:32].reshape(4, 8), n, g), 2))
    cup("16 groups of 3, top 2", 48, seeds(*groups(wdl, pot.reshape(3, 16), n, g), 2))
    s12 = seeds(*groups(wdl, pot.reshape(4, 12), n, g), 2, 8)
    cup("12 groups of 4, top 2 + 8 thirds", 72, s12)
    cup("12 groups of 4, top 2 + 8 thirds, knockout best of 3", 72, s12, 3)
    cup("12 groups of 4 twice, top 2 + 8 thirds", 144,
        seeds(*groups(wdl, pot.reshape(4, 12), n, g, 2), 2, 8))
    cup("12 groups of 4, winners + 4 runners-up", 72, s12[:, :16])
    for r in (3, 6, 8):
        cup(f"one table, {r} random matches each, top 16 knockout", 24 * r,
            random_rounds(wdl, n, r, g)[:, :16])
    o = random_rounds(wdl, n, 6, g)
    out.append(_summary("one table, 6 matches each, top 8 all play all", 144 + 28,
                        league(wdl, o[:, :8], g)[:, 0]))
    o = random_rounds(wdl, n, 22, g)
    out.append(_summary("22 matches each, top 10 all play all 10 times", 528 + 450,
                        league(wdl, o[:, :10], g, 10)[:, 0]))
    out.append(_summary("league of 48, once", 1128, league(wdl, every, g)[:, 0]))
    return out


def config_rates(config: Path) -> tuple[list[str], Tensor]:
    """Teams and kickoff goal rates [T, T] (neutral ground) of a run config's model."""
    from wcsimfw import run
    from wcsimfw.tournament import Tournament

    cfg = tomllib.loads(config.read_text())
    run.check(cfg)
    if cfg["model"]["name"] != "elo_poisson":
        raise ValueError("formats reads elo_poisson configs")
    t = Tournament.load(cfg["tournament"])
    ratings, fitted, (att, dfn) = run.elo_model(cfg, t, {})
    params = cfg["model"].get("params", {})
    number = {k: fitted[k][0] if params[k]["kind"] == "fitted" else params[k]["value"]
              for k in ("mu", "slope") if k in params}
    offsets = {k: torch.tensor([v[x] for x in t.teams], dtype=torch.float64)
               for k, v in (("attack", att), ("defence", dfn)) if v}
    rating = torch.tensor([ratings[x] for x in t.teams], dtype=torch.float64)
    return t.teams, match.pair_rates(rating, **number, **offsets)


def main() -> None:
    import polars as pl

    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python -m wcsimfw.formats CONFIG.toml [N]")
    teams, rate = config_rates(Path(sys.argv[1]))
    n = int(sys.argv[2]) if len(sys.argv) == 3 else 20_000
    print("best side:", teams[field(rate)[0][0]])
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, fmt_str_lengths=60,
                   float_precision=3):
        print(pl.DataFrame(study(rate, n)))


if __name__ == "__main__":
    main()
