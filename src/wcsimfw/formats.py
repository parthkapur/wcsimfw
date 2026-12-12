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
- `lever`: the real format (`tournament.simulate`) with one thing changed: `k` matches' worth of
  goals in one (a longer match, or a sport with k times as many scoring events), the field
  `spread` times as wide (0: all equal), or knockout ties as best-of-n series. A match is then
  scored only as win, draw or loss (1-0, 0-0, 0-1), so goal difference no longer ranks a table.

Usage: python -m wcsimfw.formats CONFIG.toml [N]   (the field of a run config at kickoff)
       python -m wcsimfw.formats CONFIG.toml levers [N]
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


def _result(rate_home: Tensor, rate_away: Tensor) -> Tensor:
    """Win/draw/loss as a 2 x 2 score matrix (1-0, 0-0, 0-1). Poisson up to 59 goals; from 12
    goals a side, a normal margin with the half-goal correction."""
    if max(rate_home.max(), rate_away.max()) < 12:
        p = match.outcome(match.poisson(rate_home, rate_away, 60))
    else:
        z, sd = rate_home - rate_away, (rate_home + rate_away).sqrt()
        cdf = torch.distributions.Normal(0.0, 1.0).cdf
        win, loss = cdf((z - 0.5) / sd), cdf((-z - 0.5) / sd)
        p = torch.stack([win, 1 - win - loss, loss], -1)
    out = torch.zeros(*p.shape[:-1], 2, 2, dtype=p.dtype)
    out[..., 1, 0], out[..., 0, 0], out[..., 0, 1] = p.unbind(-1)
    return out


def lever(t, rate: Tensor, host: Tensor | None = None, k: float = 1.0, spread: float = 1.0,
          best_of: int = 1, n: int = 40_000, seed: int = 0) -> dict:
    """The tournament `t` from kickoff with one thing changed (module text). `rate` [T, T] goal
    rates on neutral ground, `host` [places, T] log-rate bonus (`Tournament.host_bonus`)."""
    from wcsimfw.tournament import simulate

    host = t.host_bonus(0.0) if host is None else host
    off = ~torch.eye(len(rate), dtype=torch.bool)
    log = rate.log()
    mean = log[off].mean()
    r = torch.exp(mean + spread * (log - mean)) * k
    r = r * torch.exp(spread * host)[:, :, None]
    full = torch.stack([_result(a, a.mT) for a in r])
    extra = torch.stack([_result(a / 3, a.mT / 3) for a in r])
    adv = det.series(match.advance(full, extra), best_of)
    p = simulate(t, full, adv, n, seed)["exact"][:, 5]
    o = match.outcome(full[0])
    strong = (log > log.mT) & off
    h = det.entropy(p).item()
    return {"k": k, "spread": spread, "best_of": best_of,
            "better_side_points": (o[..., 0] + 0.5 * o[..., 1])[strong].mean().item(),
            "draws": o[..., 1][strong].mean().item(), "p_favourite": p.max().item(),
            "entropy": h, "contenders": 2**h, "share": det.tournament_share(p).item(),
            "p_top4": p.sort(descending=True)[0][:4].sum().item()}


def config_rates(config: Path):
    """(tournament, kickoff goal rates [T, T] on neutral ground, host bonus [places, T]) of a
    run config's model."""
    from wcsimfw import run
    from wcsimfw.tournament import Tournament

    cfg = tomllib.loads(config.read_text())
    run.check(cfg)
    if cfg["model"]["name"] != "elo_poisson":
        raise ValueError("formats reads elo_poisson configs")
    t = Tournament.load(cfg["tournament"])
    ratings, fitted, (att, dfn) = run.elo_model(cfg, t, {})
    params = cfg["model"].get("params", {})
    value = {k: fitted[k][0] if p["kind"] == "fitted" else p["value"]
             for k, p in params.items() if k in ("mu", "slope", "home")}
    number = {k: value[k] for k in ("mu", "slope") if k in value}
    offsets = {k: torch.tensor([v[x] for x in t.teams], dtype=torch.float64)
               for k, v in (("attack", att), ("defence", dfn)) if v}
    rating = torch.tensor([ratings[x] for x in t.teams], dtype=torch.float64)
    return t, match.pair_rates(rating, **number, **offsets), t.host_bonus(value.get("home", 0.0))


def main() -> None:
    import polars as pl

    args = sys.argv[1:]
    levers = args[1:2] == ["levers"]
    if not 1 <= len(args) - levers <= 2:
        sys.exit("usage: python -m wcsimfw.formats CONFIG.toml [levers] [N]")
    t, rate, host = config_rates(Path(args[0]))
    n = int(args[-1]) if len(args) - levers == 2 else 40_000 if levers else 20_000
    show = pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, fmt_str_lengths=60,
                     float_precision=3)
    if not levers:
        print("best side:", t.teams[field(rate)[0][0]])
        with show:
            print(pl.DataFrame(study(rate, n)))
        return
    for name, key, values in (("longer matches", "k", (0.5, 1, 2, 4, 8, 16, 32, 84)),
                              ("closer or wider field", "spread", (0, 0.25, 0.5, 0.75, 1, 1.5,
                                                                   2, 3)),
                              ("knockout series", "best_of", (1, 3, 5, 7))):
        print(name)
        with show:
            print(pl.DataFrame([lever(t, rate, host, n=n, **{key: v}) for v in values]))


if __name__ == "__main__":
    main()
