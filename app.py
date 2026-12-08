# 미니 앱: Streamlit 화면 하나에 Solar 호출을 이은 앱입니다.
# 실행: uv run streamlit run app.py
# "바꿀 자리" 주석 세 곳을 내 주제에 맞게 바꿉니다.
import os
import re

import requests
import streamlit as st
from dotenv import load_dotenv

from official_data import (
    NEMC_BEDS,
    NEMC_DASHBOARD,
    SEOUL_CITY_API,
    SEOUL_LIVE_AREA,
    SEOUL_LIVE_MAP,
    SPATIC_DASHBOARD,
    SPATIC_TRAFFIC,
    SUBWAY_CATALOG,
    SUBWAY_HOURLY_CATALOG,
    SUBWAY_OPERATOR,
    LiveDataError,
    compare_hourly,
    fetch_emergency_beds,
    fetch_seoul_live,
    fetch_subway_hourly,
    read_subway_hourly_snapshot,
    read_subway_snapshot,
)
from solar import chat

# 바꿀 자리: SYSTEM_PROMPT 와 생성 파라미터
SYSTEM_PROMPT = """너는 이용량 변동의 가능한 설명을 정리하는 도우미다.
입력된 이상 시간대와 참고 메모만 근거로 원인 가설을 한국어로 설명한다.
각 가설이 어떤 참고 메모와 연결되는지 밝히고, 가능성으로만 표현한다.
메모만으로 인과관계를 확정하지 않는다.
입력에 없는 날짜, 수치, 날씨, 행사, 사람, 사실을 추가하지 않는다.
각 가설에 확인할 추가 데이터 항목을 붙인다. 메모가 없으면 원인을 추측하지 말고
메모가 입력되지 않았다고 알린다. 이용량과 비교 수치는 이미 계산되어 화면에 표시되므로
새 숫자를 만들거나 입력 수치를 다시 계산하지 않는다."""
MODEL = "solar-mini-4-5"
TEMPERATURE = 0.3  # 낮을수록 같은 입력에 비슷한 답이 나옵니다
MAX_TOKENS = 2000  # 답 길이의 상한(토큰 수). 작으면 답이 중간에 잘립니다

KEY_HELP = ".env 파일에 UPSTAGE_API_KEY=키 한 줄을 적고 저장합니다. 배포한 앱은 Streamlit Secrets 에 같은 이름으로 넣습니다."


# 바꿀 자리: 기능 함수 두 자리. 기능 1 은 예시입니다. 기능 2 는 같은 모양으로 이 아래에 만듭니다
def parse_usage_data(text, unit="건"):
    """실제값과 평균값이 함께 적힌 텍스트에서 날짜별 시간당 수치를 읽습니다."""
    baseline_label = re.search(
        r"(?:최근.{0,50}?)?(?:비교\s*기준|평균)\s*[:：]?", text, flags=re.DOTALL
    )
    if not baseline_label:
        raise ValueError("비교 기준을 찾을 수 없습니다.")

    actual_text = text[:baseline_label.start()]
    baseline_text = text[baseline_label.end():]
    dates = set(re.findall(r"\b(\d{4}-\d{1,2}-\d{1,2})\b", actual_text))
    if len(dates) != 1:
        raise ValueError("분석할 날짜를 하나 입력해 주세요.")

    pair_pattern = re.compile(r"(\d{1,2})\s*시\s*([\d,]+)\s*(건|대|명)")

    def read_pairs(section):
        pairs = {}
        for hour_text, value_text, item_unit in pair_pattern.findall(section):
            if item_unit != unit:
                raise ValueError("실제값과 비교 기준에 같은 단위를 사용해 주세요.")
            hour = int(hour_text)
            value = int(value_text.replace(",", ""))
            if not 0 <= hour <= 23 or hour in pairs:
                raise ValueError("시간은 0~23시로 중복 없이 입력해 주세요.")
            pairs[hour] = value
        return pairs

    actual = read_pairs(actual_text)
    baseline = read_pairs(baseline_text)
    if not actual or not baseline:
        raise ValueError("실제 이용량과 시간대별 비교 기준을 모두 입력해 주세요.")
    if set(actual) != set(baseline):
        raise ValueError("실제 이용량과 비교 기준의 시간대를 맞춰 입력해 주세요.")
    return dates.pop(), actual, baseline


def feature_1(memo, anomalies):
    """검출된 변동 구간과 참고 메모를 연결해 가설과 추가 확인 자료를 정리합니다."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"검출된 변동 구간(앱에서 계산):\n{anomalies}\n\n"
                f"참고 메모(사용자 입력):\n{memo}"
            ),
        },
    ]
    result = chat(messages, model=MODEL, temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
    return result["choices"][0]["message"]["content"]


def feature_2(memo, anomalies, subject=None):
    """메모와 검출된 변동 구간에서 원인 가설 및 확인할 자료를 정리합니다."""
    system_prompt = """너는 이용량 변동의 원인 가설과 검증 방법을 제안한다.
아래 형식을 한국어로 작성한다.
1. 가능한 원인 가설: 입력 메모에 나온 단서와 연결해 가능성으로만 설명한다.
2. 추가 확인 데이터: 각 가설을 확인하거나 반박할 구체적인 데이터 항목을 제시한다.
서로 다른 메모 단서가 있으면 가설을 나누고 각각 확인 자료를 붙인다.
예를 들어 메모에 폭우가 있을 때만 시간대별 강수량을, 버스 지연이 있을 때만 해당 시간대의 버스 운행·지연 기록을 확인 자료로 제안한다.
메모와 시간대의 겹침은 연관 가능성일 뿐 인과관계의 증거가 아니라고 분명히 쓴다.
입력에 없는 수치, 날짜, 날씨, 행사, 인물이나 사실은 만들지 않는다.
데이터 항목은 확인을 위한 제안임을 명시하고, 확인 결과를 이미 알고 있는 것처럼 쓰지 않는다.
메모에 없는 원인은 추측하지 않는다. 근거가 부족하면 가설을 만들지 말고 필요한 메모를 안내한다."""
    subject_line = f"분석 지표: {subject}\n\n" if subject else ""
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"{subject_line}앱에서 비교 기준에 따라 검출한 변동 구간:\n{anomalies}\n\n"
                f"사용자가 입력한 참고 메모:\n{memo}"
            ),
        },
    ]
    result = chat(messages, model=MODEL, temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
    return result["choices"][0]["message"]["content"]


def error_text(error):
    # 호출 실패를 상태 코드별 한글 안내로 바꿉니다
    if isinstance(error, requests.HTTPError):
        code = error.response.status_code
        if code == 401:
            return "키가 맞지 않습니다(401). .env 의 UPSTAGE_API_KEY 를 확인합니다. 배포한 앱은 Streamlit Secrets 를 확인합니다."
        if code == 403:
            return "이 키로는 호출할 수 없습니다(403). Upstage Console 에서 크레딧을 확인합니다."
        if code == 429:
            return "요청이 많아 잠시 막혔습니다(429). 잠시 뒤 다시 누릅니다."
        return f"Solar 가 답하지 못했습니다(상태 코드 {code}). 잠시 뒤 다시 누릅니다."
    return "Solar 에 연결하지 못했습니다. 인터넷 연결을 확인하고 다시 누릅니다."


def run_feature(feature, *inputs):
    # 키를 확인하고 기능 함수를 호출합니다. 실패하면 한글 안내를 보이고 None 을 돌려줍니다
    # inputs 에는 기능 함수에 넘길 입력이 차례로 들어갑니다(예: run_feature(feature_1, text))
    if not os.getenv("UPSTAGE_API_KEY"):
        st.warning("API 키가 없어 호출하지 않았습니다. " + KEY_HELP)
        return None
    try:
        with st.spinner("Solar 가 답을 쓰고 있습니다"):
            answer = feature(*inputs)
    except (KeyError, IndexError, ValueError):  # 답이 예상과 다른 모양일 때
        st.error("Solar 가 예상과 다른 응답을 돌려줬습니다. 잠시 뒤 다시 누릅니다.")
    except requests.RequestException as error:
        st.error(error_text(error))
    else:
        if isinstance(answer, str) and answer.strip():
            return answer
        st.info("Solar 답변을 받지 못했습니다. 잠시 뒤 다시 눌러 주세요.")
    return None


load_dotenv(".env", override=True)  # 화면을 다시 그릴 때마다 .env 를 다시 읽습니다

seoul_live = st.cache_data(ttl=110, show_spinner=False)(fetch_seoul_live)
emergency_live = st.cache_data(ttl=110, show_spinner=False)(fetch_emergency_beds)


@st.cache_data(ttl=86400, show_spinner=False)
def subway_hourly():
    try:
        return fetch_subway_hourly(), False
    except LiveDataError:
        return read_subway_hourly_snapshot(), True

DEMO_SCENARIOS = {
    "지하철 환승역": {
        "metric": "승차 인원",
        "source": ("서울시 실시간 승하차", SEOUL_CITY_API),
        "usage": (
            "2026-12-07 가상 환승역 승차 인원: 07시 420명, 08시 900명, 09시 510명\n"
            "가상 최근 6개월 같은 요일 시간대별 평균: 07시 400명, 08시 600명, 09시 500명"
        ),
        "memo": "가상 상황입니다. 07시 50분부터 인근 버스가 우회 운행한다는 안내가 게시됐습니다.",
        "hypothesis": "버스 우회 안내 이후 일부 승객이 지하철로 이동했을 가능성이 있습니다.",
        "verify": "실제 버스 우회 운행 시각과 환승역의 분 단위 승차 기록을 대조합니다.",
        "scope": "공식 실시간 자료는 권역별 승하차 범위이며, 예시의 시간대별 인원과 비교 기준은 가상입니다.",
    },
    "응급실": {
        "metric": "응급실 내원 건수",
        "source": ("국립중앙의료원 가용병상 API", NEMC_BEDS),
        "usage": (
            "2026-12-04 가상 응급실 내원 건수: 19시 17건, 20시 31건, 21시 20건\n"
            "가상 최근 6개월 같은 요일 시간대별 평균: 19시 16건, 20시 18건, 21시 19건"
        ),
        "memo": "가상 상황입니다. 인근 야간 진료소가 20시에 접수를 마감한다는 공지가 있었습니다.",
        "hypothesis": "야간 진료소 접수가 끝난 뒤 일부 환자가 응급실을 찾았을 가능성이 있습니다.",
        "verify": "진료소의 실제 접수 종료 시각과 익명화된 응급실 시간대별 내원 경로 집계를 확인합니다.",
        "scope": "공식 실시간 자료는 가용병상이며, 예시의 내원 건수와 비교 기준은 가상입니다.",
    },
    "수능": {
        "metric": "순찰차 배치",
        "source": ("서울경찰청 공개 교통정보", SPATIC_DASHBOARD),
        "usage": (
            "2026-11-12 가상 수능일 순찰차 배치: 06시 2대, 07시 4대, 08시 5대, 09시 2대\n"
            "가상 최근 6개월 같은 요일 시간대별 평균: 06시 2대, 07시 2대, 08시 2대, 09시 2대"
        ),
        "memo": "가상 상황입니다. 07시부터 모의 시험장 주변의 입실 차량 안내를 강화한다는 교통 지원 공지가 있었습니다.",
        "hypothesis": "모의 시험장 차량 안내를 강화한 시간대라 순찰차 배치가 늘었을 가능성이 있습니다.",
        "verify": "교통 지원 공지와 시간대별 배치 변경 이력을 대조해 배치가 늘어난 사유를 확인합니다.",
        "scope": "서울경찰청은 교통정보를 공개합니다. 이 예시의 순찰차 배치 수와 비교 기준은 가상입니다.",
    },
}

ACTUAL_MODES = {
    "실제 지하철 환승역": ("승차 인원", "명", SEOUL_CITY_API, "같은 역의 승차 집계와 버스·열차 운행 기록"),
    "실제 응급실": ("응급실 내원 건수", "건", NEMC_BEDS, "해당 응급실의 시간대별 내원 집계와 운영 변경 기록"),
    "실제 수능": ("순찰차 배치", "대", SPATIC_DASHBOARD, "확인 권한이 있는 시간대별 배치 집계와 교통 지원 공지"),
}


def emergency_service_key():
    if key := os.getenv("NEMC_SERVICE_KEY"):
        return key
    try:
        return st.secrets.get("NEMC_SERVICE_KEY")
    except FileNotFoundError:
        return None


def select_actual_mode(label):
    st.session_state["actual_mode"] = label
    st.session_state["usage_input"] = ""
    st.session_state["memo_input"] = ""
    st.session_state.pop("active_demo", None)


def load_demo(label):
    demo = DEMO_SCENARIOS[label]
    st.session_state["usage_input"] = demo["usage"]
    st.session_state["memo_input"] = demo["memo"]
    st.session_state["active_demo"] = label
    st.session_state.pop("actual_mode", None)


@st.fragment(run_every="2m")
def show_subway_live():
    st.markdown(f"**{SEOUL_LIVE_AREA} 실시간 승하차** · [서울시 API]({SEOUL_CITY_API}) · [실시간 지도]({SEOUL_LIVE_MAP})")
    st.caption("권역 안의 지하철역을 합산한 서울시 공개 표본입니다. 수치는 인원 범위이며, 역 안의 환승 인원을 별도로 집계하지 않습니다.")
    st.button("서울시 자료 다시 조회", key="reload_subway")
    try:
        snapshot, fetched_at = seoul_live()
        rows = snapshot["subway"]
    except LiveDataError as error:
        st.warning(str(error))
        return
    st.caption(f"조회 시각 {fetched_at:%Y-%m-%d %H:%M:%S} KST · 화면을 열어 두면 2분마다 조회합니다.")
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.info("현재 응답에 승하차 수치가 없습니다.")


@st.fragment(run_every="2m")
def show_emergency_live():
    st.markdown(f"**서울 중구 응급실 가용병상** · [중앙응급의료센터 모니터링]({NEMC_DASHBOARD}) · [공공데이터포털 API]({NEMC_BEDS})")
    st.caption("가용병상은 현재 내원 건수나 실제 수용 확정 여부와 다릅니다. 실시간 내원 건수의 공개 경로는 확인되지 않았습니다.")
    key = emergency_service_key()
    if not key:
        st.info("국립중앙의료원 API 연결이 아직 설정되지 않았습니다. 위 공식 사이트에서 제공 정보를 확인할 수 있습니다.")
        return
    st.button("가용병상 다시 조회", key="reload_emergency")
    try:
        rows, fetched_at = emergency_live(key)
    except LiveDataError as error:
        st.warning(str(error))
        return
    st.caption(f"조회 시각 {fetched_at:%Y-%m-%d %H:%M:%S} KST · 기관이 입력한 시각은 표에 별도 표시")
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.info("현재 응답에 해당 지역의 병상 수치가 없습니다.")


def show_exam_sources():
    st.markdown(f"[서울경찰청 교통정보센터]({SPATIC_DASHBOARD}) · [공개 교통량 정보]({SPATIC_TRAFFIC})")
    st.info("교통량과 통제 정보는 공식 사이트에서 확인할 수 있습니다. 수능 당일 순찰차 배치 대수는 공개 실시간 수치가 확인되지 않아 표시하지 않습니다.")


def show_hourly_comparison():
    with st.expander("공식 자료로 시간대별 비교", expanded=True):
        st.markdown(f"**서울역 1호선** · [서울교통공사 일별 시간대별 공개 자료]({SUBWAY_HOURLY_CATALOG})")
        st.caption("서울 열린데이터광장의 최신 공개 파일을 자동으로 가져옵니다. 날짜를 바꾸면 직전 6개월의 같은 요일·시간대 평균이 다시 계산됩니다.")
        with st.spinner("공식 시간대별 자료를 확인하고 있습니다."):
            all_counts, fallback = subway_hourly()
        direction = st.radio("승하차 구분", ("승차", "하차"), horizontal=True)
        counts = all_counts[direction]
        if not counts:
            st.warning("현재 공식 시간대별 자료를 불러올 수 없습니다. 실시간 현황은 위에서 별도로 확인할 수 있습니다.")
            return
        days = sorted({day for day, _ in counts}, reverse=True)
        if fallback:
            st.warning("공식 사이트가 응답하지 않아 마지막으로 검증한 공개 집계 사본을 표시합니다.")
        day = st.selectbox("비교할 날짜", days)
        start, rows = compare_hourly(counts, day)
        st.caption(f"공개 자료 범위 {days[-1]} ~ {days[0]} · 비교 구간 {start} ~ 선택일 전날 · 06:00~24:00 정시 구간")
        if start < days[-1]:
            st.info("공개 이력이 6개월보다 짧습니다. 제공된 같은 요일 기록만 평균에 포함합니다.")
        st.line_chart(rows, x="시간대", y=["실제 수치", "같은 요일 평균"], x_label="시간대", y_label="인원(명)")
        st.dataframe(rows, hide_index=True)


def show_official_data():
    st.subheader("공식 자료 · 최근 6개월 비교")
    subway, emergency, exam = st.tabs(["지하철 환승역", "응급실", "수능"])
    with subway:
        show_subway_live()
        st.markdown("**서울역 1호선 공개 집계 · 6개월**")
        st.markdown(f"[서울교통공사]({SUBWAY_OPERATOR}) · [서울 열린데이터광장 승하차 원자료]({SUBWAY_CATALOG})")
        records = read_subway_snapshot()
        if records:
            st.caption(
                f"{records[0]['월']} ~ {records[-1]['월']} · 서울역 1호선 · "
                "일별 교통카드 기록을 합산한 월별 승차·하차 인원입니다."
            )
            st.bar_chart(records, x="월", y=["승차 인원", "하차 인원"], stack=False)
            st.dataframe(records, hide_index=True)
        st.info("공개 집계로 기록된 기간을 보여줍니다. 실시간 환승 인원은 이 자료에서 제공하지 않습니다.")
        show_hourly_comparison()
    with emergency:
        show_emergency_live()
    with exam:
        show_exam_sources()

# 바꿀 자리: 화면 글(탭 제목, 제목, 설명, 입력 칸 이름, 버튼 글자, 안내 문장)
st.set_page_config(page_title="시간대별 이용량 변동 분석")
live_panel = {
    "subway": show_subway_live,
    "emergency": show_emergency_live,
    "exam": show_exam_sources,
}.get(st.query_params.get("live"))
if live_panel:
    live_panel()
    st.stop()

st.title("시간대별 이용량 변동 분석")
st.write(
    "날짜, 시간대별 실제 이용량과 비교 기준을 입력하면 큰 변동 구간을 표시합니다. "
    "참고 메모는 가능한 원인을 살펴보는 데 사용합니다."
)
if not os.getenv("UPSTAGE_API_KEY"):
    st.warning("API 키가 없습니다. " + KEY_HELP)

show_official_data()
st.subheader("분석 예시 불러오기")
st.caption("예시 버튼은 날짜별 가상 수치와 최근 6개월 가상 기준을 넣습니다.")
for column, label in zip(st.columns(len(DEMO_SCENARIOS)), DEMO_SCENARIOS):
    if column.button(label, key=f"example_{label}"):
        load_demo(label)

st.subheader("실제 자료 직접 입력")
for column, label in zip(st.columns(len(ACTUAL_MODES)), ACTUAL_MODES):
    if column.button(label, key=f"actual_{label}"):
        select_actual_mode(label)

actual_label = st.session_state.get("actual_mode")
actual_mode = ACTUAL_MODES.get(actual_label)
if actual_mode:
    metric_name, required_unit, source_url, _ = actual_mode
    st.markdown(f"**{actual_label}** · 단위: **{required_unit}** · [관련 공식 출처]({source_url})")
    st.caption(f"한 날짜의 시간대별 {metric_name}와 같은 시간대의 최근 6개월 비교 기준을 적어 주세요.")
    st.caption("첫 줄에는 날짜(YYYY-MM-DD)와 실제 수치를, 다음 줄에는 ‘비교 기준:’과 같은 시간대의 기준 수치를 적습니다.")
    if actual_label == "실제 응급실":
        st.caption("공식 API의 가용병상과 내원 건수는 서로 다른 지표입니다.")

usage_text = st.text_area(
    "날짜별 이용량 데이터",
    key="usage_input",
    placeholder="날짜와 실제 이용량, 최근 6개월 같은 요일의 시간대별 비교 기준을 적어 주세요.",
    height=150,
)
memo = st.text_area(
    "참고 메모",
    key="memo_input",
    placeholder="공식 공지, 행사, 운영 변경 등 확인된 참고 사항을 적어 주세요.",
    height=160,
)

demo = DEMO_SCENARIOS.get(st.session_state.get("active_demo"))
if demo and usage_text == demo["usage"]:
    st.caption(f"가상 분석 예시 · {demo['scope']} [관련 공식 자료]({demo['source'][1]})")

if st.button("변동 분석하기", type="primary"):
    if not usage_text.strip() and not memo.strip():
        st.info("이용량 데이터와 참고 메모를 입력해 주세요.")  # 빈 입력은 호출하지 않습니다
    else:
        unit_match = re.search(r"\d{1,2}\s*시\s*[\d,]+\s*(건|대|명)", usage_text)
        unit = actual_mode[1] if actual_mode else unit_match.group(1) if unit_match else "건"
        try:
            date, actual, baseline = parse_usage_data(usage_text, unit)
        except ValueError as error:
            st.info(
                f"{error} 날짜·시간대별 실제값과 같은 시간대의 비교 기준을 모두 적어 주세요. "
                f"이 분석의 단위는 ‘{unit}’입니다."
            )
        else:
            threshold = 25
            metric = actual_mode[0] if actual_mode else demo["metric"] if demo and usage_text == demo["usage"] else "실제 수치"
            actual_column = f"{metric}({unit})"
            baseline_column = f"비교 기준({unit})"
            rows = []
            for hour in sorted(actual):
                reference = baseline[hour]
                value = actual[hour]
                if reference == 0:
                    change_pct = None
                    change_label = "비교 불가"
                else:
                    change_pct = (value - reference) / reference * 100
                    change_label = (
                        "급증" if change_pct >= threshold
                        else "급감" if change_pct <= -threshold
                        else "일반"
                    )
                row = {"날짜": date, "시간대": f"{hour:02d}:00", actual_column: value, baseline_column: reference}
                row[f"차이({unit})"] = value - reference
                row["변화율(%)"] = round(change_pct, 1) if change_pct is not None else "비교 불가"
                row["변동"] = change_label
                rows.append(row)

            st.subheader("시간대별 비교")
            st.caption("비교 기준 대비 25% 이상 증가하거나 감소한 시간대를 큰 변동으로 표시합니다.")
            st.dataframe(rows, hide_index=True, use_container_width=True)
            anomaly_rows = [row for row in rows if row["변동"] in ("급증", "급감")]
            unavailable_rows = [row for row in rows if row["변동"] == "비교 불가"]
            if unavailable_rows:
                st.info(f"비교 기준이 0{unit}인 시간대는 변화율을 계산할 수 없어 변동 판정에서 제외했습니다.")
            if not anomaly_rows:
                st.info("비교 기준 대비 25% 이상 급증하거나 급감한 시간대가 없습니다.")
            elif not memo.strip():
                st.info("큰 변동 구간은 찾았습니다. 원인 가설을 살펴보려면 참고 메모도 입력해 주세요.")
            elif actual_mode:
                st.subheader("원인 분석")
                comparisons = [
                    f"{row['시간대']} {row['변동']}: 기준 {row[baseline_column]:,}{unit}, "
                    f"당일 {row[actual_column]:,}{unit} ({row['변화율(%)']:+.1f}%)"
                    for row in anomaly_rows
                ]
                for comparison in comparisons:
                    st.write(comparison)
                answer = run_feature(feature_2, memo, f"{date}\n" + "\n".join(comparisons), metric)
                if answer:
                    st.write(answer)
                else:
                    st.write(
                        "참고 메모에 적힌 내용과 변동 시간대의 연관성을 확인해 볼 수 있습니다. "
                        f"메모의 발생 시각을 {actual_mode[3]}와 대조해 주세요."
                    )
            elif demo and usage_text == demo["usage"] and memo == demo["memo"]:
                st.subheader("원인 가설과 추가 확인 자료")
                for row in anomaly_rows:
                    st.write(
                        f"{row['시간대']} {row['변동']}: 기준 {row[baseline_column]:,}{unit}, "
                        f"당일 {row[actual_column]:,}{unit} ({row['변화율(%)']:+.1f}%)"
                    )
                st.markdown(f"**가능한 원인.** {demo['hypothesis']}")
                st.markdown(f"**추가로 확인할 자료.** {demo['verify']}")
                st.caption("가상 메모와 변동 시각의 관계를 바탕으로 한 가설입니다.")
            else:
                anomaly_text = "\n".join(
                    f"{row['날짜']} {row['시간대']}: {actual_column} {row[actual_column]}{unit}, "
                    f"비교 기준 {row[baseline_column]}{unit} ({row['변동']})"
                    for row in anomaly_rows
                )
                answer = run_feature(feature_1, memo, anomaly_text)
                if answer:
                    st.subheader("가능한 설명과 추가 확인 자료")
                    st.write(answer)
                    hypothesis_answer = run_feature(feature_2, memo, anomaly_text)
                    if hypothesis_answer:
                        st.subheader("원인 가설과 검증할 데이터")
                        st.write(hypothesis_answer)
