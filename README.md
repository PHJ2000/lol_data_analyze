# 사이드뷰 · 프로 경기 팀 비교 1.0

같은 리그에서 두 팀을 골라 진영·스플릿·패치·기간별로 비교합니다. 경기 기록을 읽어 승률과 맞대결, 10분·15분 지표, 목표 선점과 이후 승률, 시야, 포지션, 챔피언 선택과 금지를 한 보고서에 정리합니다. 기존 Streamlit 화면과 독립 실행형 터미널 도구가 같은 계산 코드를 사용합니다.

## 바로 시작하기

터미널 보고서는 Python 3.11 이상과 표준 라이브러리만 필요합니다.

```sh
python3 -m sideview --teams "Orbit Blue" "Amber Fox" --output first-report
python3 build.py
python3 dist/sideview-1.0.0.pyz --list
```

`first-report/index.html`을 열어 보세요. HTML 보고서는 인터넷 연결 없이 읽고 인쇄할 수 있습니다. `team-stats.csv`에는 비교 지표, 단위, 계산에 쓴 경기 수와 등수가 들어갑니다. 기존 출력 폴더는 덮어쓰지 않습니다.

브라우저에서 조건을 바꾸며 비교하려면 Python 3.12 환경에서 다음을 실행하세요.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

- 사이드바에서 **가상 예시**, **저장소 2023 CSV** 또는 **내 CSV**를 선택합니다. 저장소 파일이 없으면 해당 선택지는 숨깁니다. 작은 화면은 왼쪽 위의 사이드바 열기를 누르세요.
- 리그, 날짜, 스플릿, 패치, 단계와 진영을 고른 후 팀 A와 B를 지정합니다. 팀명 옆은 선택한 조건에서의 경기 수입니다.
- **표본 기준과 원본 검사**에서 최소 경기 수, 유효 경기와 제외 사유를 확인합니다. 화면 아래에는 선택한 범위의 전체 팀 성적이 있습니다.
- 보고서와 CSV를 저장하거나 **자료·필터 초기화**로 새 분석을 시작합니다. 내려받은 파일은 별도로 관리하세요.

## 보유 데이터로 보고서 만들기

```sh
python3 -m sideview --input 2023_LoL_match_data.csv --list
python3 -m sideview --input 2023_LoL_match_data.csv --league LCK --list
python3 -m sideview --input 2023_LoL_match_data.csv --league LCK \
  --teams "T1" "KT Rolster" --start 2023-01-01 --end 2023-09-03 \
  --min-games 5 --min-picks 3 --output lck-report
```

`--complete`는 모든 행이 `complete`인 경기만 선택합니다. `--stage main` 또는 `--stage playoffs`, `--side Blue` 또는 `--side Red`, `--patch`, `--split`으로 더 좁힐 수 있습니다. 팀을 지정하지 않으면 경기 수가 많은 두 팀부터 비교합니다. 동률일 때는 이름순입니다.

[Oracle’s Elixir의 경기 데이터](https://lol.timsevenhuysen.com/matchdata/)와 같은 열 구조의 UTF-8 CSV를 사용합니다. 한 파일은 최대 128 MiB, 26만 행입니다. 날짜는 `YYYY-MM-DD` 또는 시각까지 포함한 `YYYY-MM-DD HH:MM:SS`를 일관된 시간대로 입력하세요. 시간대 변환은 하지 않습니다.

| 구분 | 열 또는 규칙 |
| --- | --- |
| 경기 | `gameid, date, league, gamelength, result`. 경기 길이는 초 단위이고 승패는 1 또는 0입니다. |
| 진영 | `teamname, side, position`. Blue와 Red마다 top, jng, mid, bot, sup, team이 한 번씩 필요합니다. |
| 선택과 전투 | `champion, kills, deaths, assists`. 팀 합계 행의 챔피언은 비워도 됩니다. |
| 선택 열 | `patch, split, playoffs, datacompleteness`, `ban1`부터 `ban5`, 목표·시야·10분과 15분 지표 등입니다. 없으면 해당 지표에 표본을 더하지 않습니다. |

`gameid`가 같으면 한 경기로 묶습니다. 행 순서는 상관없습니다. 구성원이 중복되거나 승패와 소속이 맞지 않거나 팀명이 불명확하면 해당 경기를 제외합니다. 경기 ID가 없는 행은 개별 제외합니다. 여러 자료를 연결하기 전에 ID 충돌과 팀명 변경을 확인하세요. 포지션별 선수 교체는 경기 단위로 반영합니다.

## 읽는 법

- 승률은 선수 행을 더하지 않고 팀별로 경기마다 한 표씩 계산합니다. [윌슨 95% 구간](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/propconf.htm)은 표본의 불확실성을 보기 위한 보조 정보입니다. 같은 상대와의 반복 경기, 대진과 패치 차이를 통제하지 않습니다.
- 경기 길이 기준은 선택된 리그 경기들의 중앙값입니다. 진영을 선택하면 해당 진영에서 플레이한 경기만 팀별로 비교합니다. 이때 맞대결은 A팀의 지정 진영 경기입니다.
- 선점률은 해당 지표가 기록된 경기 중 먼저 획득한 비율입니다. **선점한 경기 승률**은 실제 선점한 경기만 분모에 넣습니다. 선점이 승리의 원인임을 입증하지 않습니다.
- KDA는 킬과 도움을 합해 데스 합계로 나눕니다. 데스가 0인 유효 표본은 무사망, 값 자체가 없으면 — 로 구분합니다. 킬 관여율은 팀 킬이 0이거나 수치가 맞지 않는 경기를 뺀 경기별 평균입니다.
- 각 지표의 순위는 표본 기준을 채운 두 팀 이상을 큰 수부터 정렬합니다. 예를 들어 2/9위는 유효 9팀 중 2위입니다. 경기 길이처럼 값이 크다고 유리하지 않은 항목도 같은 방향입니다.
- 선택 지표에는 승패가 모두 포함됩니다. 한 경기의 금지 횟수는 진영별 팀 행에서만 세며 중복 금지를 제거합니다. 같은 날의 최근 기록은 시각순, 시각까지 같으면 ID순입니다.

이 저장소의 원본은 2023년 1월 10일부터 9월 3일까지의 9,976경기 119,712행입니다. 한쪽 이상이 `unknown team`인 71경기를 제외해 46개 리그 9,905경기가 남습니다. LPL 755경기는 전부 부분 기록입니다. 완전 기록만 선택하면 LPL 결과가 없습니다. 이 분석은 당시 기록에 한정됩니다.

## 데이터와 실행 범위

자가 생성한 예시는 `sideview/demo.py`에 있으며 실제 경기나 선수 자료를 포함하지 않습니다. `build.py`도 외부 CSV를 묶지 않습니다. 기존 원자료를 사용한 보고서를 유료 제공하거나 재배포할 때는 출처와 별도 이용 권한을 확인하세요. 코드의 기존 MIT 라이선스 안내는 유지합니다.

개인 PC용입니다. 프로젝트 루트에서 실행하면 Streamlit은 127.0.0.1에 바인딩됩니다. 원본은 클라우드로 전송하지 않습니다. 현재 세션의 분석 상태는 서버 메모리에 있고, 브라우저에서 저장한 보고서에는 선택한 팀과 상대, 전적이 포함됩니다. 공유 전 범위를 확인하세요.

## 검사

```sh
python3 -m unittest discover -s tests
python3 build.py
python3 dist/sideview-1.0.0.pyz --output test-report
```

Streamlit이 설치된 환경에서는 화면에서 자료·필터를 전환하고 초기화하는 검사도 실행합니다.
