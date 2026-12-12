from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .analysis import Filter, compare, group_matches
from .data import DataError, load
from .demo import demo
from .render import export, html_report


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="sideview", description="두 팀의 경기별 비교 보고서를 만듭니다."
    )
    p.add_argument("--input", type=Path, help="UTF-8 경기 파일. 생략하면 가상 예시.")
    p.add_argument("--league")
    p.add_argument("--teams", nargs=2, metavar=("A", "B"))
    p.add_argument(
        "--list", action="store_true", help="리그 또는 선택 리그의 팀을 표시"
    )
    p.add_argument("--split", default="")
    p.add_argument("--patch", default="")
    p.add_argument("--stage", choices=["all", "main", "playoffs"], default="all")
    p.add_argument("--side", choices=["all", "Blue", "Red"], default="all")
    p.add_argument("--start", default="")
    p.add_argument("--end", default="")
    p.add_argument("--complete", action="store_true")
    p.add_argument("--min-picks", type=int, default=2)
    p.add_argument("--min-games", type=int, default=3)
    p.add_argument("--output", type=Path, default=Path("sideview-report"))
    args = p.parse_args(argv)
    try:
        db = load(args.input) if args.input else demo()
        if args.list and not args.league:
            for league in db.leagues:
                print(
                    f"{league}\t{sum(g.blue.team.league == league for g in db.games)}"
                )
            return 0
        league = args.league or ("LCK" if "LCK" in db.leagues else db.leagues[0])
        options = Filter(
            league,
            args.split,
            args.patch,
            args.start,
            args.end,
            args.stage,
            args.side,
            args.complete,
        )
        games, teams = group_matches(db, options)
        order = sorted(teams, key=lambda n: (-len(teams[n]), n.casefold()))
        if args.list:
            for name in order:
                print(f"{name}\t{len(teams[name])}")
            return 0
        if len(order) < 2:
            raise DataError("두 개 이상의 팀이 포함되도록 필터를 변경하세요.")
        left, right = args.teams or order[:2]
        data = compare(db, options, left, right, args.min_picks, args.min_games)
        source = "가상 예시" if db.synthetic else "사용자 CSV"
        html = html_report(data, source)
        csv = export(data, source)
        args.output.mkdir(parents=True, exist_ok=False)
        with (args.output / "index.html").open("x", encoding="utf-8") as f:
            f.write(html)
        with (args.output / "team-stats.csv").open("xb") as f:
            f.write(csv)
        print(
            f"완료 · {league} {len(games)}경기 · {left} / {right} · {args.output}/index.html"
        )
        return 0
    except FileExistsError:
        print(
            "출력 폴더가 이미 있습니다. --output으로 새 폴더를 지정하세요.",
            file=sys.stderr,
        )
    except OSError:
        print("파일 경로와 읽기·쓰기 권한을 확인하세요.", file=sys.stderr)
    except DataError as exc:
        print(str(exc), file=sys.stderr)
    return 2
