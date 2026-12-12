"""활성 스크립트나 원격 자산을 포함하지 않는 비교 보고서."""

from __future__ import annotations

import csv
import io
from html import escape
from importlib.resources import files

from .analysis import Stat
from .data import SIDES


def e(value):
    return escape(str(value), quote=True)


def clock(n):
    seconds = round(n)
    return f"{seconds // 60}:{seconds % 60:02}"


def display(stat: Stat):
    n = stat.value
    if n is None:
        return "무사망" if stat.unit == "kda" and stat.n else "—"
    if stat.unit == "%":
        return f"{n:.1%}"
    if stat.unit == "sec":
        return clock(n)
    if stat.unit == "diff":
        return f"{n:+,.1f}"
    return f"{n:,.2f}"


def rate(value):
    return f"{value * 100:.1f}%"


def safe(value):
    if isinstance(value, str) and value.lstrip().startswith(
        ("=", "+", "-", "@", "＝", "＋", "－", "＠")
    ):
        return "'" + value
    return value


def export(data, source):
    text = io.StringIO(newline="")
    writer = csv.writer(text)
    writer.writerow(
        [
            "자료",
            "리그",
            "시작",
            "종료",
            "스플릿",
            "패치",
            "단계",
            "진영",
            "완전 기록만",
            "팀",
            "구분",
            "지표",
            "수치",
            "단위",
            "유효 경기",
            "내림차순 순위",
            "순위 대상 팀",
        ]
    )
    f = data["options"]
    for t in data["teams"]:
        prefix = [
            source,
            f.league,
            data["start"],
            data["end"],
            f.split,
            f.patch,
            f.stage,
            f.side,
            int(f.complete),
            t["name"],
        ]

        def emit(section, label, stat, rank=("", ""), prefix=prefix):
            value = stat.value
            if stat.unit == "%" and value is not None:
                value = round(value * 100, 6)
            elif value is not None:
                value = round(value, 6)
            unit = {"sec": "초", "%": "%", "kda": "KDA", "diff": "차이", "": "평균"}[
                stat.unit
            ]
            writer.writerow(
                [safe(v) for v in [*prefix, section, label, value, unit, stat.n, *rank]]
            )

        for section, fields in t["panel"].items():
            for label, stat in fields.items():
                emit(section, label, stat, t["ranks"].get(label, ("", "")))
        for role in t["roles"]:
            for field, label in [
                ("kda", "KDA"),
                ("kp", "킬 관여율"),
                ("gold", "15분 골드 차이"),
            ]:
                emit(role["name"], label, role[field])
        for c in t["picks"]:
            emit(
                "챔피언 승률", c["name"], Stat(c["wins"] / c["count"], c["count"], "%")
            )
            emit("챔피언 KDA", c["name"], c["kda"])
    return text.getvalue().encode("utf-8-sig")


def team_card(t, letter):
    n, wins, p = t["n"], t["wins"], t["rate"]
    lo, hi = t["ci"]
    recent = t["recent"]
    chips = "".join(
        f'<span class="{"sv-win" if v["win"] else "sv-loss"}" title="{e(v["date"])} · {e(v["opponent"])}">{"승" if v["win"] else "패"}</span>'
        for v in reversed(recent)
    )
    return f"""<section class="sv-team sv-{letter}">
    <div class="sv-name"><span>{letter.upper()}</span><h2>{e(t["name"])}</h2></div>
    <div class="sv-score"><strong>{rate(p)}</strong><span>{wins}승 {n - wins}패 · {n}경기</span></div>
    <div class="sv-meter"><i style="width:{p * 100:.4f}%"></i></div>
    <div class="sv-sub">승률 95% 구간 &nbsp; {rate(lo)} – {rate(hi)}</div>
    <div class="sv-streak"><span>최근 {len(recent)}경기</span><div>{chips}</div></div></section>"""


def direct(data):
    records = data["direct"]
    restriction = (
        " · A팀 " + data["options"].side + " 기준"
        if data["options"].side != "all"
        else ""
    )
    if not records:
        return (
            '<div class="sv-direct">이 조건에서 두 팀이 맞붙은 기록이 없습니다.'
            + restriction
            + "</div>"
        )
    wins = sum(r["win"] for r in records)
    latest = records[-1]
    return f"""<div class="sv-direct"><span>맞대결 {len(records)}경기{restriction}</span>
    <strong><b class="sv-ink-a">A &nbsp;{wins}</b><span> – </span><b class="sv-ink-b">{len(records) - wins}&nbsp; B</b></strong>
    <span>최근 {e(latest["date"])} · {"A" if latest["win"] else "B"} 승</span></div>"""


def measure(t, section, label):
    stat = t["panel"][section][label]
    rank = t["ranks"].get(label)
    ranktext = f" · {rank[0]}/{rank[1]}위" if rank else ""
    return f"<b>{display(stat)}</b><small>{stat.n}경기{ranktext}</small>"


def compare_section(data, section):
    a, b = data["teams"]
    lines = []
    for label in a["panel"][section]:
        lines.append(
            f'<tr><td>{measure(a, section, label)}</td><th scope="row">{e(label)}</th><td>{measure(b, section, label)}</td></tr>'
        )
    return f"""<section class="sv-box"><h3>{section}</h3>
      <table class="sv-compare"><thead><tr><th class="sv-ink-a">A팀</th><th>지표</th><th class="sv-ink-b">B팀</th></tr></thead>
      <tbody>{"".join(lines)}</tbody></table></section>"""


def detail_table(title, headers, rows):
    heads = "".join(f'<th scope="col">{e(name)}</th>' for name in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{e(item)}</td>" for item in row) + "</tr>"
        for row in rows
    )
    return f'<section class="sv-detail"><h4>{e(title)}</h4><div class="sv-scroll" tabindex="0" role="region" aria-label="{e(title)}"><table><thead><tr>{heads}</tr></thead><tbody>{body}</tbody></table></div></section>'


def profile(t, letter):
    content = f'<section class="sv-box sv-{letter}"><div class="sv-name"><span>{letter.upper()}</span><h3>{e(t["name"])}</h3></div>'

    def measured(stat):
        return display(stat) + f" ({stat.n})"

    roles = [
        (
            r["name"],
            measured(r["kp"]),
            measured(r["gold"]),
            display(r["kda"]),
            r["top"]["name"],
        )
        for r in t["roles"]
    ]
    content += detail_table(
        "포지션 · 괄호 안은 유효 경기 수",
        ("포지션", "관여율", "GD15", "KDA", "최다 선택"),
        roles,
    )
    if t["picks"]:
        content += detail_table(
            "많이 선택한 챔피언",
            ("이름", "선택", "승리", "승률", "KDA"),
            [
                (
                    p["name"],
                    p["count"],
                    p["wins"],
                    rate(p["wins"] / p["count"]),
                    display(p["kda"]),
                )
                for p in t["picks"][:10]
            ],
        )
    else:
        content += '<p class="sv-sub">최소 선택 수를 채운 챔피언이 없습니다.</p>'
    for label, key in [
        ("우리 팀이 금지", "own_bans"),
        ("상대가 금지", "opponent_bans"),
    ]:
        tags = "".join(
            f"<span>{e(name)} <b>{count}</b></span>" for name, count in t[key]
        )
        content += (
            f'<h4>{label}</h4><div class="sv-tags">{tags or "확인된 기록 없음"}</div>'
        )
    recent = [
        (
            v["date"],
            v["opponent"],
            "승" if v["win"] else "패",
            v["side"],
            f"{v['kills']}/{v['deaths']}/{v['assists']}",
        )
        for v in t["recent"]
    ]
    content += detail_table(
        "최근 경기 · 날짜 내림차순",
        ("날짜", "상대", "결과", "진영", "킬/데스/도움"),
        recent,
    )
    return content + "</section>"


def content(data, source):
    f = data["options"]
    parts = [
        f.league,
        f.split or "전체 스플릿",
        "패치 " + (f.patch or "전체"),
        {"main": "일반 경기", "playoffs": "플레이오프", "all": "전체 단계"}[f.stage],
        f.side if f.side in SIDES else "양 진영",
        "완전 기록만" if f.complete else "부분 기록 포함",
    ]
    heading = " &nbsp;·&nbsp; ".join(e(v) for v in parts)
    source_note = "가상 예시 · 실제 경기 아님" if source == "가상 예시" else source
    a, b = data["teams"]
    sections = "".join(compare_section(data, section) for section in a["panel"])
    notes = f"""<section class="sv-box sv-note"><h3>읽는 법</h3>
    <p>경기 길이의 중앙값은 {clock(data["cutoff"])}입니다. 선택한 리그와 기간에서 경기 한 건씩 계산했습니다.</p>
    <p>각 값 아래의 경기 수는 실제 계산에 쓴 표본입니다. {data["peer_minimum"]}경기 이상 기록한 팀이 둘 이상이면 큰 값부터 순위를 매기고 동률은 같은 등수로 둡니다.</p>
    <p>승률 구간은 윌슨 방식입니다. 반복 대진과 일정 차이는 보정하지 않았습니다. 선점 후 승률은 조건부 집계이며 인과관계를 뜻하지 않습니다.</p>
    <p>경기당 기록은 팀 합계 행에서만 가져옵니다. KDA는 킬과 도움 합계를 데스 합계로 나눕니다. 값이 없으면 — 로 표시합니다.</p>
    <p>포지션별 관여율은 팀 킬이 있는 경기의 평균입니다. GD15는 15분 시점의 골드 차이입니다.</p></section>"""
    skipped = (
        " · ".join(e(k) + " " + str(v) + "경기" for k, v in data["errors"].items())
        or "제외한 경기 없음"
    )
    return f"""<article class="sv">
     <header class="sv-hero">
      <div class="sv-brand"><b>◩ &nbsp; SIDEVIEW</b><span>{e(source_note)}</span></div>
      <h1>팀 비교 리포트</h1><div>{heading}</div>
      <div>{data["start"]} ~ {data["end"]} &nbsp;·&nbsp; {data["total"]:,}경기 · {data["peers"]}팀 · 부분 기록 {data["partial"]:,}경기</div>
     </header>
     <div class="sv-grid sv-leaders">{team_card(a, "a")}{team_card(b, "b")}</div>
     {direct(data)}
     <div class="sv-head"><h2>경기 지표</h2><span>유효 표본과 내림차순 순위</span></div>
     <div class="sv-grid">{sections}{notes}</div>
     <div class="sv-head"><h2>포지션과 선택</h2><span>최소 {data["threshold"]}회 선택 · 상위 10개 · 금지는 각 8개</span></div>
     <div class="sv-grid">{profile(a, "a")}{profile(b, "b")}</div>
     <footer class="sv-foot">원본 전체 검사 &nbsp;·&nbsp; {skipped} · 식별 불가 {data["skipped"]}행 · 잘못된 보조값 {data["invalid"]}개<br>
     상대가 금지한 챔피언은 해당 경기의 상대 팀 기록입니다. 금지 대상이나 의도를 추정하지 않습니다. 시각이 같으면 경기 ID순입니다.</footer></article>"""


def css():
    return files("sideview").joinpath("report.css").read_text(encoding="utf-8")


def html_report(data, source):
    return (
        '<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'"><title>사이드뷰 · 팀 비교 리포트</title><style>body{margin:0;background:#f2f5fa;padding:24px 3%} @media(max-width:600px){body{padding:10px}}'
        + css()
        + "</style></head><body><main>"
        + content(data, source)
        + "</main></body></html>"
    )
