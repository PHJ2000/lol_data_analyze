"""Sideview · 이 기기에서 쓰는 두 팀 비교 도구."""

from datetime import date
from pathlib import Path

import streamlit as st

from sideview.analysis import Filter, compare, group_matches
from sideview.data import DataError, load
from sideview.demo import demo, sample_bytes
from sideview.render import content, css, export, html_report

LOCAL = Path(__file__).resolve().parent / "2023_LoL_match_data.csv"


def sidebar(db):
    prefix = "filter-" + str(st.session_state.revision) + "-"
    league = st.sidebar.selectbox(
        "리그",
        db.leagues,
        key=prefix + "league",
        index=db.leagues.index("LCK") if "LCK" in db.leagues else 0,
    )
    prefix += league + "-"
    rows = [g.blue.team for g in db.games if g.blue.team.league == league]
    first = date.fromisoformat(rows[0].day)
    last = date.fromisoformat(rows[-1].day)
    periods = st.sidebar.date_input(
        "기간",
        (first, last),
        min_value=first,
        max_value=last,
        format="YYYY-MM-DD",
        key=prefix + "date",
    )
    if not periods or len(periods) < 2:
        st.info("기간의 시작일과 종료일을 모두 고르세요.")
        st.stop()
    splits = sorted({r.split for r in rows if r.split})
    patches = sorted({r.patch for r in rows if r.patch})
    split = st.sidebar.selectbox(
        "스플릿", ["", *splits], key=prefix + "split", format_func=lambda v: v or "전체"
    )
    patch = st.sidebar.selectbox(
        "패치", ["", *patches], key=prefix + "patch", format_func=lambda v: v or "전체"
    )
    stage = st.sidebar.selectbox(
        "단계",
        ["all", "main", "playoffs"],
        key=prefix + "stage",
        format_func={"all": "전체", "main": "일반 경기", "playoffs": "플레이오프"}.get,
    )
    side = st.sidebar.selectbox(
        "진영",
        ["all", "Blue", "Red"],
        key=prefix + "side",
        format_func={"all": "양 진영", "Blue": "블루", "Red": "레드"}.get,
    )
    complete = st.sidebar.checkbox(
        "완전 기록만 사용",
        key=prefix + "complete",
        help="datacompleteness가 complete인 경기만 선택합니다.",
    )
    with st.sidebar.expander("표본 기준과 원본 검사"):
        picks = st.number_input(
            "챔피언 최소 선택 수", 1, 1000, value=2, key=prefix + "picks"
        )
        peers = st.number_input(
            "순위 최소 경기 수", 1, 1000, value=3, key=prefix + "peers"
        )
        st.write(
            f"입력 {db.row_count:,}행 · 유효 {len(db.games):,}경기 · {len(db.leagues)}개 리그"
        )
        for reason, n in db.errors.items():
            st.text(f"{reason} · {n:,}경기")
        st.write(
            f"식별 불가 {db.skipped_rows:,}행 · 잘못된 선택값 {db.invalid_values}개"
        )
    return (
        Filter(
            league,
            split,
            patch,
            periods[0].isoformat(),
            periods[1].isoformat(),
            stage,
            side,
            complete,
        ),
        picks,
        peers,
    )


def run():
    st.set_page_config(
        page_title="사이드뷰 · 팀 비교",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.sidebar.title("사이드뷰")
    st.sidebar.write("CSV 경기 기록을 비교하세요. 이 PC의 현재 세션에서 처리합니다.")
    sources = ["가상 예시"]
    if LOCAL.is_file():
        sources.append("저장소 2023 CSV")
    sources.append("내 CSV")
    revision = st.session_state.get("revision", 0)
    generation = st.session_state.get("generation", 0)
    source = st.sidebar.radio("자료 선택", sources, key=f"source-{generation}")
    upload = None
    if source == "내 CSV":
        upload = st.sidebar.file_uploader(
            "UTF-8 경기 파일", ["csv"], max_upload_size=128, key=f"file-{generation}"
        )
    if st.sidebar.button("자료·필터 초기화"):
        for k in list(st.session_state):
            del st.session_state[k]
        st.session_state.generation = generation + 1
        st.session_state.revision = revision
        st.rerun()
    value = (source, upload.file_id if upload else None)
    if st.session_state.get("current") != value:
        st.session_state.pop("collection", None)
        st.session_state.pop("current", None)
        if source == "내 CSV" and upload is None:
            st.title("경기 기록을 열어 주세요")
            st.info(
                "한 경기마다 양 진영 각각의 팀 합계 한 행과 선수 다섯 행이 필요합니다."
            )
            st.download_button(
                "가상 경기 양식 받기",
                sample_bytes(),
                "sideview-demo.csv",
                "text/csv",
                on_click="ignore",
            )
            return
        with st.spinner("경기별 진영과 포지션을 대조하는 중입니다."):
            try:
                db = (
                    demo()
                    if source == "가상 예시"
                    else load(
                        LOCAL if source == "저장소 2023 CSV" else upload.getvalue()
                    )
                )
            except (DataError, OSError) as exc:
                st.error(
                    str(exc)
                    if isinstance(exc, DataError)
                    else "원본 파일에 접근할 수 없습니다."
                )
                return
            st.session_state.revision = revision + 1
            st.session_state.current = value
            st.session_state.collection = db
    db = st.session_state.collection
    filters, threshold, minimum = sidebar(db)
    try:
        games, teams = group_matches(db, filters)
        order = sorted(teams, key=lambda k: (-len(teams[k]), k.casefold()))
        if len(order) < 2:
            raise DataError("두 팀 이상의 경기 기록이 필요합니다. 필터를 변경하세요.")
        a, b = st.columns(2)

        def team_label(team):
            return f"{team} · {len(teams[team])}경기"

        key = str(st.session_state.revision) + "-" + filters.league
        left = a.selectbox(
            "비교할 팀 A", order, key=key + "-left", format_func=team_label
        )
        right = b.selectbox(
            "비교할 팀 B",
            [t for t in order if t != left],
            key=key + "-right",
            format_func=team_label,
        )
        if not left or not right:
            return
        data = compare(db, filters, left, right, threshold, minimum)
    except DataError as exc:
        st.warning(str(exc))
        return
    source = "가상 예시" if db.synthetic else source
    with st.container(horizontal=True):
        st.download_button(
            "HTML 보고서",
            html_report(data, source).encode("utf-8"),
            "sideview.html",
            "text/html",
            type="primary",
            on_click="ignore",
        )
        st.download_button(
            "비교 지표 CSV",
            export(data, source),
            "sideview.csv",
            "text/csv",
            on_click="ignore",
        )
        with st.popover("분석 기준"):
            st.write(
                "한 경기에서 팀 합계와 선수 5명의 기록을 구분합니다. 승률과 KDA는 서로 다른 분모를 씁니다. 순위는 표시된 표본 기준을 넘긴 팀끼리만 비교합니다."
            )
            st.write(
                "경기 중 기록되지 않은 항목은 유효 경기 수에서 빠집니다. 원본 검사는 사이드바의 표본 기준에서 확인할 수 있습니다."
            )
            st.caption(
                "보유한 자료의 활용 범위를 확인하세요. 보고서는 팀명과 분석 결과를 포함합니다."
            )
    if data["partial"]:
        st.info(
            f"선택한 {len(games):,}경기 중 {data['partial']:,}경기가 부분 기록입니다. 누락한 지표는 — 로 표시합니다."
        )
    st.html("<style>" + css() + "</style>" + content(data, source))
    with st.expander("선택 범위의 전체 팀 성적"):
        st.caption("표본이 적은 팀은 몇 경기만으로도 비율이 크게 바뀝니다.")
        standings = []
        for team, records in teams.items():
            wins = sum(group.team.win for group, _ in records)
            standings.append(
                {
                    "팀": team,
                    "경기": len(records),
                    "승": wins,
                    "패": len(records) - wins,
                    "승률 (%)": round(wins * 100 / len(records), 1),
                }
            )
        st.dataframe(
            sorted(
                standings,
                key=lambda item: (-item["승률 (%)"], -item["경기"], item["팀"]),
            ),
            hide_index=True,
        )


if __name__ == "__main__":
    run()
