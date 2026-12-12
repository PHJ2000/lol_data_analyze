"""행 순서에 관계없이 한 경기의 팀과 선수 기록을 분리한다."""

from __future__ import annotations

import csv
import io
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TextIO

ROLES = ("top", "jng", "mid", "bot", "sup")
ROLE_NAMES = ("탑", "정글", "미드", "바텀", "서포터")
ROSTER = (*ROLES, "team")
SIDES = ("Blue", "Red")
OBJECTIVES = {
    "firstblood": "선취점",
    "firstdragon": "첫 드래곤",
    "firstherald": "첫 전령",
    "firstbaron": "첫 바론",
    "firsttower": "첫 포탑",
    "firstmidtower": "첫 미드 포탑",
    "firsttothreetowers": "포탑 3개 선취",
}
TIME_METRICS = tuple(
    f"{k}at{t}"
    for t in [10, 15]
    for k in ("golddiff", "xpdiff", "kills", "deaths", "assists")
)
TEAM_FIELDS = (
    *OBJECTIVES,
    *TIME_METRICS,
    "wardsplaced",
    "wardskilled",
    "towers",
    "dragons",
    "barons",
    "controlwardsbought",
)
REQUIRED = (
    "gameid",
    "date",
    "league",
    "teamname",
    "position",
    "side",
    "result",
    "gamelength",
    "champion",
    "kills",
    "deaths",
    "assists",
)
MAX_BYTES = 128 * 1024 * 1024
MAX_ROWS = 260_000


class DataError(ValueError):
    """입력 오류를 원본 행 내용이나 경로 없이 알린다."""


@dataclass(slots=True)
class Entry:
    day: str
    timestamp: str
    league: str
    split: str
    patch: str
    playoffs: int | None
    name: str
    side: str
    role: str
    win: int
    seconds: int
    champion: str
    kills: int
    deaths: int
    assists: int
    partial: bool
    metrics: dict[str, float | None]
    bans: tuple[str, ...]


@dataclass(slots=True)
class Squad:
    team: Entry
    picks: tuple[Entry, ...]


@dataclass(slots=True)
class Game:
    key: str
    blue: Squad
    red: Squad
    partial: bool

    def pairs(self):
        return ((self.blue, self.red), (self.red, self.blue))


@dataclass
class Collection:
    games: list[Game]
    row_count: int
    errors: dict[str, int]
    skipped_rows: int
    invalid_values: int
    synthetic: bool = False

    @property
    def leagues(self):
        return sorted({g.blue.team.league for g in self.games})


def text(raw, optional=False):
    value = unicodedata.normalize("NFC", raw).strip()
    if (
        len(value) > 128
        or (not optional and not value)
        or any(unicodedata.category(c) in ("Cc", "Cf", "Cs") for c in value)
    ):
        raise DataError("문자열·필수 항목 오류")
    return value


def integer(raw, limit=10000):
    if not re.fullmatch(r"[0-9]{1,7}(?:\.0+)?", raw) or int(float(raw)) > limit:
        raise DataError("경기 시간·승패·KDA 오류")
    return int(float(raw))


def number(raw, key):
    try:
        value = float(raw)
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(value) or abs(value) > 1e8:
        return None
    if key in OBJECTIVES and value not in (0, 1):
        return None
    if not key.startswith(("golddiff", "xpdiff")) and (
        value < 0 or not value.is_integer()
    ):
        return None
    return value


def read_table(file: TextIO) -> Collection:
    header_line = file.readline(16385)
    if not header_line or len(header_line) > 16384 or "\0" in header_line:
        raise DataError("첫 줄이 열 이름인 UTF-8 CSV를 사용하세요.")
    try:
        headers = [
            h.strip().lower()
            for h in next(csv.reader([header_line.lstrip("\ufeff")], strict=True))
        ]
    except csv.Error as e:
        raise DataError("열 이름을 읽지 못했습니다.") from e
    if len(headers) > 300 or len(set(headers)) != len(headers):
        raise DataError("열 이름의 개수와 중복을 확인하세요.")
    missing = [k for k in REQUIRED if k not in headers]
    if missing:
        raise DataError("필수 열이 없습니다 · " + ", ".join(missing))
    indices = {k: i for i, k in enumerate(headers)}
    synthetic = False
    entries = defaultdict(list)
    invalid = {}
    ignored = optional_errors = row_count = 0

    def lines():
        while True:
            line = file.readline(65537)
            if not line:
                break
            if len(line) > 65536 or line.count(",") > 2000:
                raise DataError("한 줄이 너무 길거나 열이 많습니다.")
            yield line

    try:
        for fields in csv.reader(lines(), strict=True):
            row_count += 1
            if row_count > MAX_ROWS:
                raise DataError("한 번에 26만 행까지 읽습니다. 리그나 시기로 나누세요.")
            if (
                len(fields) <= indices["gameid"]
                or not fields[indices["gameid"]].strip()
            ):
                ignored += 1
                continue
            try:
                key = text(fields[indices["gameid"]])
            except DataError:
                ignored += 1
                continue
            if key in invalid:
                continue

            def get(k, fields=fields):
                return fields[indices[k]].strip() if k in indices else ""

            try:
                if len(fields) != len(headers):
                    raise DataError("열 개수 불일치")
                if len(entries[key]) >= 12:
                    raise DataError("중복 경기 행")
                role = get("position").lower()
                side = get("side").title()
                if role not in ROSTER or side not in SIDES:
                    raise DataError("포지션·진영 불일치")
                try:
                    raw_date = get("date").replace("/", "-")
                    dt = datetime.fromisoformat(raw_date)
                    if dt.tzinfo is not None:
                        raise ValueError()
                    day = dt.date().isoformat()
                except ValueError as e:
                    raise DataError("경기 날짜 오류") from e
                if get("source_kind") == "sideview-demo":
                    synthetic = True
                seconds = integer(get("gamelength"), 14400)
                if not seconds:
                    raise DataError("경기 시간 오류")
                metrics = {}
                for metric in (
                    TEAM_FIELDS if role == "team" else ("golddiffat15", "xpdiffat15")
                ):
                    raw = get(metric)
                    if raw.lower() in ("", "na", "null", "nan", "none", "n/a"):
                        continue
                    if (metric.endswith("at15") and seconds < 900) or (
                        metric.endswith("at10") and seconds < 600
                    ):
                        continue
                    value = number(raw, metric)
                    if value is None:
                        optional_errors += 1
                    else:
                        metrics[metric] = value
                bans = ()
                if role == "team":
                    bans = tuple(
                        dict.fromkeys(
                            text(v)
                            for i in range(1, 6)
                            if (v := get(f"ban{i}"))
                            and v.lower() not in ("none", "nan", "no ban", "-", "noban")
                        )
                    )
                entries[key].append(
                    Entry(
                        day,
                        dt.isoformat(),
                        text(get("league")),
                        text(get("split"), True),
                        text(get("patch"), True),
                        integer(get("playoffs"), 1) if get("playoffs") else None,
                        text(get("teamname")),
                        side,
                        role,
                        integer(get("result"), 1),
                        seconds,
                        text(get("champion"), role == "team"),
                        integer(get("kills")),
                        integer(get("deaths")),
                        integer(get("assists")),
                        get("datacompleteness").lower() != "complete",
                        metrics,
                        bans,
                    )
                )
            except DataError as exc:
                invalid[key] = str(exc)
                entries.pop(key, None)
    except csv.Error as e:
        raise DataError("CSV의 인용 부호나 셀 크기를 확인하세요.") from e
    games = []
    for key, rows in entries.items():
        slots = {(e.side, e.role): e for e in rows}
        if len(rows) != 12 or len(slots) != 12:
            invalid[key] = "진영별 5명과 팀 행 불일치"
            continue
        if (
            len(
                {
                    (r.timestamp, r.league, r.split, r.patch, r.playoffs, r.seconds)
                    for r in rows
                }
            )
            != 1
        ):
            invalid[key] = "날짜·리그·패치·경기 길이 불일치"
            continue
        blue, red = (
            Squad(slots[side, "team"], tuple(slots[side, role] for role in ROLES))
            for side in SIDES
        )
        if any(
            s.team.name.casefold() in ("unknown team", "unknown", "n/a", "-")
            for s in (blue, red)
        ):
            invalid[key] = "소속 팀 불명"
            continue
        if (
            blue.team.name == red.team.name
            or blue.team.win + red.team.win != 1
            or any(
                p.win != s.team.win or p.name != s.team.name
                for s in [blue, red]
                for p in s.picks
            )
        ):
            invalid[key] = "팀명·승패 불일치"
            continue
        for objective in OBJECTIVES:
            if blue.team.metrics.get(objective) == red.team.metrics.get(objective) == 1:
                for team in (blue.team, red.team):
                    team.metrics.pop(objective)
                optional_errors += 2
        games.append(Game(key, blue, red, any(r.partial for r in rows)))
    if not games:
        raise DataError(
            "완성된 경기가 없습니다. 경기마다 양 진영의 선수 5명과 팀 합계 한 행이 필요합니다."
        )
    games.sort(key=lambda game: (game.blue.team.timestamp, game.key))
    return Collection(
        games,
        row_count,
        dict(Counter(invalid.values())),
        ignored,
        optional_errors,
        synthetic,
    )


def load(source: bytes | Path) -> Collection:
    try:
        if isinstance(source, bytes):
            if len(source) > MAX_BYTES:
                raise DataError("128 MiB 이내의 CSV만 열 수 있습니다.")
            with io.TextIOWrapper(
                io.BytesIO(source), encoding="utf-8-sig", newline=""
            ) as file:
                return read_table(file)
        if source.stat().st_size > MAX_BYTES:
            raise DataError("128 MiB 이내의 CSV만 열 수 있습니다.")
        with source.open(encoding="utf-8-sig", newline="") as file:
            return read_table(file)
    except UnicodeError as e:
        raise DataError("UTF-8로 다시 저장한 CSV를 사용하세요.") from e
