"""Determinism: how much of a match, or of a tournament, is decided by who is better.

Football sentence: in some sports the better side nearly always wins; in football a single goal
can turn the match, so the cup often goes to somebody else, and these numbers say how often.
Pipeline place: evaluation (reads probabilities of matches and of tournaments; any sport).
Numbers: nothing is fitted, except the two spreads of the margin model.

- Match: `skill_share`, the part of the variance of results that the forecast explains, 0 (a coin)
  to 1 (the better side always wins). By the law of total variance, Var(y) = Var(p) + E[p(1 - p)]
  when the forecast p is calibrated: skill plus luck.
- Series: `series`, P(win a best-of-n), the other way to play more.
- Tournament: `entropy` of who wins it (bits), `contenders` = 2^entropy (as open as a cup between
  that many equal sides), and `tournament_share` = 1 - entropy / log2(teams), 0 (all equal) to 1
  (known before it starts).
- Margin model: `margins`, for a sport with no ratings at all. The margin of a match is the gap in
  strength plus luck; strengths ~ N(0, s^2) are new in each edition, luck ~ N(0, n^2). Fitted:
  s and n, by exact marginal likelihood (a Gaussian mixed model). For two sides drawn at random,
  skill share = 2 s^2 / (2 s^2 + n^2) and P(better side ahead) = 1/2 + arctan(d) / pi, with
  d = sqrt(2) s / n. Events k = points^2 / n^2 (the scores that count) and edge =
  sqrt(2) s / points, so d = edge * sqrt(k).
"""

from __future__ import annotations

import math
import random

import torch
from torch import Tensor


def skill_share(p: Tensor, y: Tensor) -> tuple[float, float]:
    """(skill share, standard error over matches) of forecasts p of results y (1 won, 0.5 level,
    0 lost): 1 - E[(y - p)^2] / Var(y)."""
    p, y = torch.as_tensor(p).double(), torch.as_tensor(y).double()
    var = y.var(unbiased=False)
    d = 1 - (y - p) ** 2 / var
    return d.mean().item(), (d.std() / len(d) ** 0.5).item()


def series(p: Tensor | float, n: int) -> Tensor | float:
    """P(win a best-of-n series) at P(win one match) p, n odd, matches independent."""
    k = n // 2 + 1
    return sum(math.comb(k - 1 + i, i) * p**k * (1 - p) ** i for i in range(k))


def entropy(p: Tensor) -> Tensor:
    """Entropy in bits of distributions over the last axis."""
    return -torch.special.xlogy(p, p).sum(-1) / math.log(2)


def contenders(p: Tensor) -> Tensor:
    """Number of equal sides that would make the title as open."""
    return 2 ** entropy(p)


def tournament_share(p: Tensor) -> Tensor:
    """1 - entropy / log2(number of entrants)."""
    return 1 - entropy(p) / math.log2(p.shape[-1])


def _edition(ms):
    """One edition in eigen form: the margins seen through A^T A (A: who met whom)."""
    ix = {t: i for i, t in enumerate(sorted({m[0] for m in ms} | {m[1] for m in ms}))}
    A = torch.zeros(len(ms), len(ix), dtype=torch.float64)
    for k, m in enumerate(ms):
        A[k, ix[m[0]]], A[k, ix[m[1]]] = 1, -1
    y = torch.tensor([m[2] - m[3] for m in ms], dtype=torch.float64)
    lam, V = torch.linalg.eigh(A.T @ A)
    keep = lam > 1e-8  # the rest of the margin is luck only
    z = (V.T @ (A.T @ y))[keep] ** 2 / lam[keep]
    return lam[keep], z, (y @ y - z.sum()).clamp_min(0), len(ms)


def _fit(eds):
    """(s, n) by marginal likelihood: n^2 profiled out, a grid on r = s^2 / n^2."""
    r = torch.logspace(-3, 2.5, 400, dtype=torch.float64)
    q, logdet, m = torch.zeros_like(r), torch.zeros_like(r), 0
    for lam, z, rest, k in eds:
        w = 1 + r[:, None] * lam
        q, logdet, m = q + (z / w).sum(-1) + rest, logdet + w.log().sum(-1), m + k
    i = int((-0.5 * (m * (q / m).log() + logdet)).argmax())
    n2 = (q[i] / m).item()
    return math.sqrt(r[i].item() * n2), math.sqrt(n2)


def _share(s, n):
    d = math.sqrt(2) * s / n
    return d * d / (1 + d * d), 0.5 + math.atan(d) / math.pi


def margins(editions: list[list[tuple]], boot: int = 200, seed: int = 0) -> dict:
    """Margin model of one sport. `editions`: one list of (team, team, score, score) per edition.
    Standard errors: bootstrap over editions."""
    pre = [_edition(e) for e in editions]
    s, n = _fit(pre)
    share, ahead = _share(s, n)
    rng = random.Random(seed)
    b = torch.tensor([_share(*_fit([rng.choice(pre) for _ in pre])) for _ in range(boot)])
    pts = sum(m[2] + m[3] for e in editions for m in e) / sum(map(len, editions))
    return {"editions": len(editions), "matches": sum(map(len, editions)), "points": pts,
            "noise_sd": n, "spread_sd": s, "events": pts**2 / n**2, "edge": math.sqrt(2) * s / pts,
            "skill_share": share, "share_se": b[:, 0].std().item(), "p_ahead": ahead,
            "p_ahead_se": b[:, 1].std().item()}
