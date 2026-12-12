"""외부 경기 기록이나 로고를 포함하지 않는 예시 생성기."""

import csv
import io
from datetime import date, timedelta
from itertools import combinations
from random import Random

from .data import OBJECTIVES, REQUIRED, ROLES, SIDES, TEAM_FIELDS, load


def sample_bytes():
    header = [
        *REQUIRED,
        "source_kind",
        "datacompleteness",
        "split",
        "patch",
        "playoffs",
        *TEAM_FIELDS,
        *[f"ban{i}" for i in range(1, 6)],
    ]
    f = io.StringIO(newline="")
    out = csv.DictWriter(f, fieldnames=header)
    out.writeheader()
    rng = Random(778)
    roster = [
        "Aster",
        "Nimbus",
        "Orchid",
        "Pioneer",
        "Quill",
        "Raven",
        "Stella",
        "Vista",
        "Willow",
        "Zinnia",
        "Tide",
        "Cobalt",
        "Plum",
        "Bay",
        "Eclipse",
        "Jade",
        "Iris",
        "Silver",
        "Coral",
        "Lilac",
        "Neon",
    ]
    for lg, clubs in [
        ("NORTH", ("Orbit Blue", "Amber Fox", "Maple Nine", "Cloud Works")),
        ("SOUTH", ("Deep Current", "Nova South", "Moonbay", "Jet Coast")),
    ]:
        for g, (a, b) in enumerate(list(combinations(clubs, 2)) * 10):
            series = rng.sample(roster, 20)
            teams = (a, b) if (g // 6) % 2 else (b, a)
            win = rng.choice(SIDES)
            seconds = rng.randint(1250, 2750)
            partial = g % 19 == 2
            common = {
                "source_kind": "sideview-demo",
                "gameid": f"{lg}-{g:03}",
                "league": lg,
                "date": (date(2026, 3, 1) + timedelta(days=g)).isoformat(),
                "gamelength": seconds,
                "datacompleteness": "partial" if partial else "complete",
                "playoffs": int(g >= 48),
                "split": "봄",
                "patch": f"1.{g // 15 + 1:02}",
            }
            obj = {k: rng.choice(SIDES) for k in OBJECTIVES}
            if seconds < 1500:
                obj["firstbaron"] = ""
            gold10 = rng.randint(-2200, 2450)
            gold15 = gold10 + rng.randint(-1850, 1850)
            xp10 = rng.randint(-1700, 1700)
            xp15 = xp10 + rng.randint(-1300, 1300)
            kills = {
                side: rng.randint(11, 23) if side == win else rng.randint(1, 15)
                for side in SIDES
            }
            for idx, (side, team) in enumerate(zip(SIDES, teams)):
                other = SIDES[1 - idx]
                sign = 1 if side == "Blue" else -1
                base = {
                    **common,
                    "teamname": team,
                    "side": side,
                    "result": int(side == win),
                }
                k = rng.choices(range(5), weights=[2, 2, 3, 4, 1], k=kills[side])
                d = rng.choices(range(5), k=kills[other])
                assists = 0
                for j, role in enumerate(ROLES):
                    amt = rng.randint(0, len(k) - k.count(j))
                    assists += amt
                    out.writerow(
                        {
                            **base,
                            "position": role,
                            "champion": series[idx * 5 + j],
                            "kills": k.count(j),
                            "deaths": d.count(j),
                            "assists": amt,
                            "golddiffat15": round(
                                sign * gold15 / 5 + rng.randint(-560, 560)
                            )
                            if not partial
                            else "",
                        }
                    )
                extra = {}
                if not partial:
                    extra = {
                        field: int(winner == side) for field, winner in obj.items()
                    }
                    for t, gold, xp in [(10, gold10, xp10), (15, gold15, xp15)]:
                        for key, n in [
                            ("kills", len(k)),
                            ("deaths", len(d)),
                            ("assists", assists),
                        ]:
                            extra[f"{key}at{t}"] = round(n * t * 55 / seconds)
                        extra["golddiffat" + str(t)] = gold * sign
                        extra["xpdiffat" + str(t)] = xp * sign
                out.writerow(
                    {
                        **base,
                        **extra,
                        "position": "team",
                        "kills": len(k),
                        "deaths": len(d),
                        "assists": assists,
                        "wardsplaced": rng.randint(60, 120),
                        "wardskilled": rng.randint(24, 66),
                        "towers": rng.randint(6, 11)
                        if win == side
                        else rng.randint(0, 6),
                        "dragons": rng.randint(0, 3),
                        "barons": int(obj["firstbaron"] == side),
                        "controlwardsbought": rng.randint(12, 42),
                        **{f"ban{i + 1}": series[10 + 5 * idx + i] for i in range(5)},
                    }
                )
    return f.getvalue().encode("utf-8-sig")


def demo():
    return load(sample_bytes())
