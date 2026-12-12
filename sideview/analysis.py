"""명시적 분모를 갖는 두 팀 비교. 결측을 0으로 치환하지 않는다."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from math import sqrt
from statistics import fmean, median

from .data import OBJECTIVES, ROLE_NAMES, Collection, DataError


@dataclass(frozen=True)
class Filter:
    league: str
    split: str = ""
    patch: str = ""
    start: str = ""
    end: str = ""
    stage: str = "all"
    side: str = "all"
    complete: bool = False

    def select(self, db: Collection):
        if self.side not in ("Blue", "Red", "all") or self.stage not in (
            "all",
            "main",
            "playoffs",
        ):
            raise DataError("진영이나 단계 필터가 잘못되었습니다.")
        try:
            for s in (self.start, self.end):
                if s and date.fromisoformat(s).isoformat() != s:
                    raise ValueError()
        except ValueError as exc:
            raise DataError("날짜를 YYYY-MM-DD로 지정하세요.") from exc
        if self.start and self.end and self.start > self.end:
            raise DataError("시작일이 종료일보다 늦습니다.")
        for game in db.games:
            t = game.blue.team
            if self.league != t.league or (self.complete and game.partial):
                continue
            if self.split and self.split != t.split:
                continue
            if self.patch and self.patch != t.patch:
                continue
            if self.stage != "all" and t.playoffs != int(self.stage == "playoffs"):
                continue
            if (self.start and t.day < self.start) or (self.end and t.day > self.end):
                continue
            yield game


def divide(n, d):
    return n / d if d else None


def wilson(wins, n):
    if n == 0:
        return None
    z = 1.959963984540054
    p = wins / n
    mid = p + z * z / (2 * n)
    spread = z * sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return max(0, (mid - spread) / (1 + z * z / n)), min(
        1, (mid + spread) / (1 + z * z / n)
    )


@dataclass(frozen=True)
class Stat:
    value: float | None
    n: int
    unit: str = ""


def mean(values, unit=""):
    valid = [v for v in values if v is not None]
    return Stat(fmean(valid) if valid else None, len(valid), unit)


def kda(rows, minute=None):
    if minute:
        stats = [
            tuple(
                r.metrics.get(f"{column}at{minute}")
                for column in ("kills", "deaths", "assists")
            )
            for r in rows
        ]
        valid = [s for s in stats if None not in s]
    else:
        valid = [(r.kills, r.deaths, r.assists) for r in rows]
    return Stat(
        divide(sum(k + a for k, d, a in valid), sum(d for k, d, a in valid)),
        len(valid),
        "kda",
    )


def objective(rows, key):
    success = [r for r in rows if r.metrics.get(key) == 1]
    return mean((r.metrics.get(key) for r in rows), "%"), mean(
        (r.win for r in success), "%"
    )


def numbers(matches, cutoff):
    rows = [s.team for s, other in matches]
    panel = {
        "경기 결과": {
            "승률": mean((r.win for r in rows), "%"),
            "평균 경기 시간": mean((r.seconds for r in rows), "sec"),
            "중앙값 미만 승률": mean((r.win for r in rows if r.seconds < cutoff), "%"),
            "중앙값 이상 승률": mean((r.win for r in rows if r.seconds >= cutoff), "%"),
            "블루 승률": mean((r.win for r in rows if r.side == "Blue"), "%"),
            "레드 승률": mean((r.win for r in rows if r.side == "Red"), "%"),
            "팀 KDA": kda(rows),
        },
        "초반 격차": {},
        "주요 목표 선점": {},
        "선점한 경기 승률": {},
        "시야와 포탑": {},
    }
    for minute in [10, 15]:
        for key, label in [("golddiff", "골드 차이"), ("xpdiff", "경험치 차이")]:
            panel["초반 격차"][f"{minute}분 {label}"] = mean(
                (r.metrics.get(key + "at" + str(minute)) for r in rows), "diff"
            )
        panel["초반 격차"][f"{minute}분 팀 KDA"] = kda(rows, minute)
    for key, label in OBJECTIVES.items():
        take, rate = objective(rows, key)
        panel["주요 목표 선점"][label] = take
        panel["선점한 경기 승률"][label] = rate
    for key, label in [
        ("wardsplaced", "설치한 와드"),
        ("wardskilled", "제거한 와드"),
        ("controlwardsbought", "구매한 제어 와드"),
        ("towers", "파괴한 포탑"),
        ("dragons", "드래곤"),
        ("barons", "바론"),
    ]:
        panel["시야와 포탑"][label] = mean(r.metrics.get(key) for r in rows)
    return panel


def group_matches(db, options):
    games = list(options.select(db))
    if not games:
        raise DataError(
            "필터에 맞는 경기가 없습니다. 기간이나 완전 기록 조건을 확인하세요."
        )
    grouped = defaultdict(list)
    for game in games:
        for team, opponent in game.pairs():
            if options.side == "all" or team.team.side == options.side:
                grouped[team.team.name].append((team, opponent))
    return games, dict(grouped)


def picks_summary(entries):
    by_champ = defaultdict(list)
    for player in entries:
        by_champ[player.champion].append(player)
    rows = []
    for champion, group in by_champ.items():
        wins = sum(r.win for r in group)
        rows.append(
            {
                "name": champion,
                "wins": wins,
                "count": len(group),
                "kda": kda(group),
                "roles": ", ".join(sorted({r.role for r in group})),
            }
        )
    return sorted(rows, key=lambda x: (-x["count"], -x["wins"], x["name"]))


def profile(name, records, panels, threshold, peer_minimum):
    games = [m[0].team for m in records]
    peer_ranks = {}
    for section, fields in panels[name].items():
        for label, value in fields.items():
            if value.value is None or value.n < peer_minimum:
                continue
            peers = [
                panel[section][label].value
                for panel in panels.values()
                if panel[section][label].n >= peer_minimum
                and panel[section][label].value is not None
            ]
            if len(peers) < 2:
                continue
            peer_ranks[label] = (sum(v > value.value for v in peers) + 1, len(peers))
    roles = []
    for idx, role in enumerate(ROLE_NAMES):
        players = [team.picks[idx] for team, _ in records]
        roles.append(
            {
                "name": role,
                "kda": kda(players),
                "kp": mean(
                    (
                        divide((p.kills + p.assists), t.kills)
                        if p.kills + p.assists <= t.kills
                        else None
                        for p, t in zip(players, games)
                    ),
                    "%",
                ),
                "gold": mean((r.metrics.get("golddiffat15") for r in players), "diff"),
                "top": picks_summary(players)[0],
            }
        )
    picks = [
        c
        for c in picks_summary([p for m, _ in records for p in m.picks])
        if c["count"] >= threshold
    ]
    bans = Counter(b for t, _ in records for b in t.team.bans)
    rejects = Counter(b for _, other in records for b in other.team.bans)
    n = len(records)
    wins = sum(r.win for r in games)
    recent = [
        {
            "date": t.team.day,
            "side": t.team.side,
            "opponent": o.team.name,
            "win": t.team.win,
            "kills": t.team.kills,
            "deaths": t.team.deaths,
            "assists": t.team.assists,
            "patch": t.team.patch,
        }
        for t, o in reversed(records[-12:])
    ]
    return {
        "name": name,
        "n": n,
        "wins": wins,
        "rate": wins / n,
        "ci": wilson(wins, n),
        "panel": panels[name],
        "ranks": peer_ranks,
        "roles": roles,
        "picks": picks,
        "own_bans": bans.most_common(8),
        "opponent_bans": rejects.most_common(8),
        "recent": recent,
    }


def compare(
    db: Collection, options: Filter, left: str, right: str, threshold=2, peer_minimum=3
):
    if not 1 <= threshold <= 1000 or not 1 <= peer_minimum <= 1000:
        raise DataError("최소 표본은 1~1000 사이입니다.")
    games, grouped = group_matches(db, options)
    if left == right or left not in grouped or right not in grouped:
        raise DataError("서로 다른 두 팀의 경기가 있는지 확인하세요.")
    cutoff = median(g.blue.team.seconds for g in games)
    panels = {name: numbers(records, cutoff) for name, records in grouped.items()}
    teams = [
        profile(name, grouped[name], panels, threshold, peer_minimum)
        for name in [left, right]
    ]
    direct = []
    for a, b in grouped[left]:
        if b.team.name == right:
            direct.append(
                {
                    "date": a.team.day,
                    "win": a.team.win,
                    "side": a.team.side,
                    "patch": a.team.patch,
                    "seconds": a.team.seconds,
                }
            )
    return {
        "options": options,
        "total": len(games),
        "partial": sum(g.partial for g in games),
        "peers": len(grouped),
        "cutoff": cutoff,
        "start": games[0].blue.team.day,
        "end": games[-1].blue.team.day,
        "teams": teams,
        "direct": direct,
        "threshold": threshold,
        "peer_minimum": peer_minimum,
        "errors": db.errors,
        "skipped": db.skipped_rows,
        "invalid": db.invalid_values,
    }
