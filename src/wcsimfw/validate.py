"""Validate: score a model only on tournaments its fit has not seen.

Football sentence: judge a forecaster on tournaments it did not study: hide one tournament, fit
on the rest, forecast the hidden one, and do that for each; or, as in real life, fit only on the
tournaments played before.
Pipeline place: evaluation (fit -> held-out score), for any fit and any per-match score, e.g.
`match.fit_poisson` and `match.poisson_nll`. Numbers: nothing is fitted here.

- `held_out`: per-row score [N] where each group (a tournament) is scored by a fit that did not
  see it. Leave one group out by default; `prequential=True` fits only on the groups before it
  (in the order they first appear, so give rows in date order). Rows not scored are nan.
- Compare two models with `evaluate.paired` on the rows both scored: the same matches are
  scored, so the shared luck cancels.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor


def held_out(group: Sequence, fit: Callable[[Tensor], object],
             score: Callable[[object, Tensor], Tensor], train: Tensor | None = None,
             only: Sequence | None = None, prequential: bool = False) -> Tensor:
    """Per-row held-out score. `fit(mask)` fits on the rows of a bool mask [N] and returns
    anything `score(model, mask)` takes, which returns the scores [mask.sum()] of those rows.
    `train` [N] bool: rows a fit may use (e.g. before the test tournament); `only`: the groups
    to score (default all; the first group is not scored when `prequential`)."""
    labels = list(dict.fromkeys(group))
    g = torch.tensor([labels.index(x) for x in group])
    train = torch.ones(len(g), dtype=torch.bool) if train is None else train
    out = torch.full((len(g),), float("nan"), dtype=torch.float64)
    for k, x in enumerate(labels):
        if only is not None and x not in only:
            continue
        test = g == k
        rest = train & ((g < k) if prequential else ~test)
        if rest.any():
            out[test] = score(fit(rest), test).double()
    return out
