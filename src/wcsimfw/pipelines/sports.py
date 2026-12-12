"""Sports pipeline: the match scores of many sports, one edition (or season) at a time.

Football sentence: to say how much of a World Cup the better side decides, put it next to other
sports' World Cups, where a match has many more scores, and see where football falls.
Pipeline place: data -> processed artifact (input to `determinism.margins`). Nothing is fitted;
league seasons lose their mean home margin (half from each side), so it is not read as strength.

Input (`raw/sports/` of the dataset; see its SOURCE.md):
- `match_score_dataset_*.csv`: the main men's international tournament of 12 team sports.
- `football_w.csv`: women's internationals; `rugby.csv`: rugby union internationals.
- `nba.csv`, `nfl.csv`, `nhl.json`, `gl*.zip` (MLB): league games.
Men's football comes from `raw/international_results` (as `elo.history`).

Rows kept: World Cup or main tournament editions from 1986 with 8 matches or more; league regular
seasons from 2010-11 with over 200 games.

Output (`$WCSIMFW_DATA/processed/sports-v1/`, Parquet + manifest.json):
- `editions`: sport, edition, a, b, sa, sb (scores of side a and side b).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import polars as pl

from wcsimfw import data, determinism, elo

ARTIFACT = "sports-v1"  # new version when the table changes
COLS = ["sport", "edition", "a", "b", "sa", "sb"]


def _number(x):
    try:
        return float(str(x).split("(")[0].replace("–", "-").strip())
    except ValueError:
        return None


def _tournaments(raw: Path):
    for f in sorted(raw.glob("match_score_dataset_*.csv")):
        sport = f.stem.removeprefix("match_score_dataset_")
        for r in list(csv.reader(open(f, encoding="utf-8-sig")))[1:]:
            # the files name their columns in different orders: read them by what they hold
            v = [_number(x) for x in r[1:5]]
            names = [x.strip() for x, n in zip(r[1:5], v, strict=True) if n is None and x.strip()]
            v = [n for n in v if n is not None]
            if len(names) == len(v) == 2 and names[0] != names[1]:
                yield sport, r[0], *names, *v
    for m in elo.history("9999"):
        if m["competition"] == "FIFA World Cup":
            yield "football (men)", m["date"][:4], m["home"], m["away"], *map(float, m["goals"])
    for r in csv.DictReader(open(raw / "football_w.csv", encoding="utf-8")):
        if r["tournament"] == "FIFA World Cup" and r["home_score"] not in ("", "NA"):
            yield ("football (women)", r["date"][:4], r["home_team"], r["away_team"],
                   float(r["home_score"]), float(r["away_score"]))
    for r in csv.DictReader(open(raw / "rugby.csv", encoding="utf-8")):
        c = r["competition"].upper()
        if "WORLD CUP" in c and "QUAL" not in c and r["home_team_score"] and r["away_team_score"]:
            yield ("rugby union", r["date"][:4], r["home_team_fullname"],
                   r["away_team_fullname"], float(r["home_team_score"]),
                   float(r["away_team_score"]))


def _leagues(raw: Path):
    """League regular-season games: (sport, season, date, home, away, home score, away score)."""
    for r in csv.DictReader(open(raw / "nba.csv", encoding="utf-8")):
        if r["is_home"] == "1" and r["score1"] not in ("", "NA") and r["playoff"] in ("", "NA"):
            yield ("basketball (NBA)", r["season"], r["date"], r["team1"], r["team2"],
                   float(r["score1"]), float(r["score2"]))
    for r in csv.DictReader(open(raw / "nfl.csv", encoding="utf-8")):
        if r["home_score"] not in ("", "NA") and r["game_type"] == "REG":
            yield ("American football (NFL)", r["season"], r["gameday"], r["home_team"],
                   r["away_team"], float(r["home_score"]), float(r["away_score"]))
    for r in json.load(open(raw / "nhl.json"))["data"]:
        if r["gameType"] == 2 and r["gameStateId"] == 7 and r["homeScore"] is not None and (
                r["homeScore"] + r["visitingScore"] > 0):
            yield ("ice hockey (NHL)", str(r["season"]), r["gameDate"], str(r["homeTeamId"]),
                   str(r["visitingTeamId"]), float(r["homeScore"]), float(r["visitingScore"]))
    for f in sorted(raw.glob("gl*.zip")):
        z = zipfile.ZipFile(f)
        for r in csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]), "latin-1")):
            if r[9] and r[10]:
                yield ("baseball (MLB)", r[0][:4], f"{r[0][:4]}-{r[0][4:6]}-{r[0][6:]}", r[6], r[3],
                       float(r[10]), float(r[9]))


def build(raw: Path | None = None, out: Path | None = None) -> Path:
    raw = raw or data.fetch(["raw/sports/*"]) / "raw/sports"
    out = out or data.data_dir() / "processed" / ARTIFACT
    out.mkdir(parents=True, exist_ok=True)
    cups = (pl.DataFrame(list(_tournaments(raw)), schema=COLS, orient="row")
            .filter((pl.col("edition") >= "1986") & (pl.len().over("sport", "edition") >= 8)))
    h = (pl.col("sa") - pl.col("sb")).mean().over("sport", "edition") / 2  # home margin
    leagues = (pl.DataFrame(list(_leagues(raw)), schema=["sport", "edition", "date", *COLS[2:]],
                            orient="row")
               .filter((pl.col("date") >= "2010-07") & (pl.len().over("sport", "edition") > 200))
               .with_columns(pl.col("sa") - h, pl.col("sb") + h).drop("date"))
    editions = pl.concat([cups, leagues])
    editions.write_parquet(out / "editions.parquet")
    (out / "manifest.json").write_text(json.dumps({
        "data_revision": data.REVISION, "rows": {"editions": editions.height},
        "files": {"editions": hashlib.sha256((out / "editions.parquet").read_bytes()).hexdigest()},
    }, indent=2))
    return out


def load() -> pl.DataFrame:
    return pl.read_parquet(data.processed(ARTIFACT, build) / "editions.parquet")


def margins(editions: pl.DataFrame | None = None, boot: int = 200) -> pl.DataFrame:
    """`determinism.margins` for each sport, least decided by strength first."""
    editions = load() if editions is None else editions
    rows = []
    for (sport,), g in editions.group_by(["sport"], maintain_order=True):
        eds = [e.select(COLS[2:]).rows() for _, e in g.group_by(["edition"], maintain_order=True)]
        rows.append({"sport": sport, **determinism.margins(eds, boot)})
    return pl.DataFrame(rows).sort("skill_share")


if __name__ == "__main__":
    with pl.Config(tbl_rows=30, tbl_cols=-1, tbl_width_chars=200, float_precision=3):
        print(margins())
