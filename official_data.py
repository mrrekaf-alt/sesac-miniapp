"""공개 승하차 자료와 사용자가 가져온 집계 자료를 비교합니다."""

import calendar
import csv
import io
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from statistics import mean
from urllib.parse import quote, unquote
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import requests


SUBWAY_CATALOG = "https://data.seoul.go.kr/dataList/OA-12914/F/1/datasetView.do"
SUBWAY_OPERATOR = "https://www.seoulmetro.co.kr/"
SEOUL_CITY_API = "https://data.seoul.go.kr/dataList/OA-21285/A/1/datasetView.do"
SEOUL_LIVE_AREA = "광화문·덕수궁"
SEOUL_LIVE_MAP = "https://data.seoul.go.kr/SeoulRtd/"
NEMC_DASHBOARD = "https://dw.nemc.or.kr/nemcMonitoring/mainmgr/Main.do"
NEMC_BEDS = "https://www.data.go.kr/data/15000563/openapi.do"
SPATIC_DASHBOARD = "https://www.spatic.go.kr/spatic/main/index.do"
SPATIC_TRAFFIC = "https://www.spatic.go.kr/spatic/main/trafficlist.do"
SUBWAY_SNAPSHOT = Path(__file__).resolve().parent / "data" / "seoul_station_monthly.csv"
KST = ZoneInfo("Asia/Seoul")


class LiveDataError(Exception):
    """공개 데이터 요청 또는 응답을 처리할 수 없을 때 사용합니다."""


def _get_xml(url, params=None):
    try:
        response = requests.get(url, params=params, timeout=(4, 10))
        response.raise_for_status()
        return ElementTree.fromstring(response.content)
    except (requests.RequestException, ElementTree.ParseError):
        raise LiveDataError("공식 자료를 불러오지 못했습니다. 잠시 뒤 다시 조회해 주세요.") from None


def _nonnegative_int(value):
    try:
        number = int(value)
        return number if number >= 0 else None
    except (TypeError, ValueError):
        return None


def fetch_seoul_live():
    # 서울시 명세에 공개된 샘플 조회입니다. 등록된 계정 키는 전송하지 않습니다.
    area = quote(SEOUL_LIVE_AREA, safe="")
    root = _get_xml(f"http://openapi.seoul.go.kr:8088/sample/xml/citydata/1/5/{area}")
    if root.findtext(".//AREA_NM") != SEOUL_LIVE_AREA:
        raise LiveDataError("광화문·덕수궁 권역 응답을 확인할 수 없습니다.")

    def band(entry, prefix):
        low = _nonnegative_int(entry.findtext(prefix + "_MIN"))
        high = _nonnegative_int(entry.findtext(prefix + "_MAX"))
        if low is None or high is None or low > high:
            return None
        return f"{low:,}~{high:,}"

    subway = []
    entry = root.find(".//LIVE_SUB_PPLTN")
    if entry is not None:
        for minutes in (5, 10, 30):
            boarding = band(entry, f"SUB_{minutes}WTHN_GTON_PPLTN")
            alighting = band(entry, f"SUB_{minutes}WTHN_GTOFF_PPLTN")
            if boarding is not None or alighting is not None:
                subway.append({"집계 구간": f"최근 {minutes}분", "승차(명)": boarding, "하차(명)": alighting})

    commerce = []
    entry = root.find(".//LIVE_CMRCL_STTS[AREA_SH_PAYMENT_CNT]")
    if entry is not None:
        payments = _nonnegative_int(entry.findtext("AREA_SH_PAYMENT_CNT"))
        if payments is not None:
            commerce.append({
                "공식 갱신 시각(KST)": entry.findtext("CMRCL_TIME"),
                "신한카드 결제(건)": payments,
                "상권 상태": entry.findtext("AREA_CMRCL_LVL"),
            })

    plaza = []
    entry = root.find(".//LIVE_PPLTN_STTS[AREA_PPLTN_MIN]")
    if entry is not None:
        population = band(entry, "AREA_PPLTN")
        if population is not None:
            plaza.append({
                "공식 갱신 시각(KST)": entry.findtext("PPLTN_TIME"),
                "체류 추정 인원(명)": population,
                "혼잡도": entry.findtext("AREA_CONGEST_LVL"),
            })
    return {"subway": subway, "commerce": commerce, "plaza": plaza}, datetime.now(KST)


def fetch_emergency_beds(service_key):
    root = _get_xml(
        "https://apis.data.go.kr/B552657/ErmctInfoInqireService/getEmrrmRltmUsefulSckbdInfoInqire",
        params={"serviceKey": unquote(service_key), "STAGE1": "서울특별시", "STAGE2": "중구", "pageNo": 1, "numOfRows": 100},
    )
    if root.findtext(".//resultCode") not in {"0", "00", "0000"}:
        raise LiveDataError("국립중앙의료원 API 응답을 확인할 수 없습니다. 발급 상태와 서비스 이용 승인을 확인해 주세요.")
    rows = []
    for item in root.findall(".//item"):
        name = item.findtext("dutyName")
        if not name:
            continue
        raw_time = item.findtext("hvidate")
        try:
            updated_at = datetime.strptime(raw_time, "%Y%m%d%H%M%S").strftime("%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            updated_at = None
        rows.append({
            "응급의료기관": name,
            "가용병상(개)": _nonnegative_int(item.findtext("hvec")),
            "기관 입력 시각(KST)": updated_at,
        })
    return rows, datetime.now(KST)


def six_months_before(day):
    year = day.year - (day.month <= 6)
    month = (day.month + 5) % 12 + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def read_hourly_csv(raw):
    for encoding in ("utf-8-sig", "cp949"):
        try:
            reader = csv.DictReader(io.StringIO(raw.decode(encoding)))
            break
        except UnicodeError:
            continue
    else:
        raise ValueError("CSV 파일을 UTF-8 또는 CP949로 저장해 주세요.")
    if not reader.fieldnames or not {"날짜", "시간", "수치"} <= set(reader.fieldnames):
        raise ValueError("CSV에 날짜, 시간, 수치 열이 필요합니다.")
    counts = {}
    for line, row in enumerate(reader, 2):
        try:
            day = date.fromisoformat(row["날짜"].strip())
            hour = int(row["시간"])
            count = int(row["수치"])
            if not 0 <= hour <= 23 or count < 0 or (day, hour) in counts:
                raise ValueError
        except (AttributeError, TypeError, ValueError):
            raise ValueError(f"{line}행에 잘못되었거나 중복된 날짜, 시간, 수치가 있습니다.") from None
        counts[day, hour] = count
    if not counts:
        raise ValueError("CSV에 비교할 행이 없습니다.")
    return counts


def compare_hourly(counts, target):
    start = six_months_before(target)
    baseline = defaultdict(list)
    for (day, hour), count in counts.items():
        if start <= day < target and day.weekday() == target.weekday():
            baseline[hour].append(count)

    rows = []
    for (day, hour), actual in sorted(counts.items()):
        if day != target:
            continue
        samples = baseline[hour]
        average = mean(samples) if samples else None
        rows.append({
            "시간대": f"{hour:02d}:00",
            "실제 수치": actual,
            "같은 요일 평균": round(average, 2) if average is not None else None,
            "비교 표본 수": len(samples),
            "기준 대비 변화율(%)": round((actual / average - 1) * 100, 1) if average else None,
        })
    return start, rows


def read_subway_snapshot():
    if not SUBWAY_SNAPSHOT.is_file():
        return []
    with SUBWAY_SNAPSHOT.open(encoding="utf-8", newline="") as file:
        return [
            {"월": row["월"], "승차 인원": int(row["승차 인원"]), "하차 인원": int(row["하차 인원"])}
            for row in csv.DictReader(file)
        ]
