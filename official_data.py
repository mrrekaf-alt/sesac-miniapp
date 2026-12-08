"""공개 승하차 자료와 사용자가 가져온 집계 자료를 비교합니다."""

import calendar
import csv
import io
import re
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from statistics import mean
from urllib.parse import quote, unquote
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import requests


SUBWAY_CATALOG = "https://data.seoul.go.kr/dataList/OA-12914/F/1/datasetView.do"
SUBWAY_HOURLY_CATALOG = "https://data.seoul.go.kr/dataList/OA-12921/A/1/datasetView.do"
SUBWAY_OPERATOR = "https://www.seoulmetro.co.kr/"
SEOUL_CITY_API = "https://data.seoul.go.kr/dataList/OA-21285/A/1/datasetView.do"
SEOUL_LIVE_AREA = "광화문·덕수궁"
SEOUL_LIVE_MAP = "https://data.seoul.go.kr/SeoulRtd/"
NEMC_DASHBOARD = "https://dw.nemc.or.kr/nemcMonitoring/mainmgr/Main.do"
NEMC_BEDS = "https://www.data.go.kr/data/15000563/openapi.do"
SPATIC_DASHBOARD = "https://www.spatic.go.kr/spatic/main/index.do"
SPATIC_TRAFFIC = "https://www.spatic.go.kr/spatic/main/trafficlist.do"
SUBWAY_SNAPSHOT = Path(__file__).resolve().parent / "data" / "seoul_station_monthly.csv"
SUBWAY_HOURLY_SNAPSHOT = SUBWAY_SNAPSHOT.with_name("seoul_station_hourly.csv")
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

    road = None
    try:
        speed = float(root.findtext(".//AVG_ROAD_DATA/ROAD_TRAFFIC_SPD", ""))
        stamp = datetime.fromisoformat(root.findtext(".//AVG_ROAD_DATA/ROAD_TRAFFIC_TIME", ""))
        if 0 <= speed < float("inf"):
            road = (stamp.strftime("%Y-%m-%d %H:%M"), speed)
    except ValueError:
        pass
    return {"subway": subway, "road": road}, datetime.now(KST)


NEMC_BOARD = "https://mediboard.nemc.or.kr"


def fetch_public_beds():
    """공개 상황판의 서울시 응답에서 서울 중구 일반 응급실 병상을 읽습니다."""
    try:
        response = requests.get(
            NEMC_BOARD + "/api/v1/dashboard/emergency/hospital",
            params={"emogDesc": "11"}, timeout=(4, 10),
        )
        response.raise_for_status()
        items = response.json()["result"]["data"]
        rows = []
        for item in items:
            if item.get("emogDstr") != "1124" or not item.get("emogDesc"):
                continue
            value = item.get("generalRealTimeBed")
            if not isinstance(value, int) or not item.get("updateDate"):
                continue
            stamp = datetime.fromisoformat(item["updateDate"])
            rows.append({"응급의료기관": item["emogDesc"], "가용병상(개)": value,
                         "상황판 갱신 시각(KST)": stamp.strftime("%Y-%m-%d %H:%M:%S")})
        if not rows:
            raise ValueError
        return rows, datetime.now(KST)
    except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError):
        raise LiveDataError("중앙응급의료센터에서 서울 중구의 병상 관측값을 가져오지 못했습니다.") from None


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


def parse_subway_hourly(raw):
    """서울교통공사 공개 파일에서 서울역 1호선 승하차의 정시 구간을 읽습니다."""
    for encoding in ("utf-8-sig", "cp949"):
        try:
            reader = csv.DictReader(io.StringIO(raw.decode(encoding)))
            break
        except UnicodeError:
            continue
    else:
        raise ValueError("공식 파일의 인코딩을 읽을 수 없습니다.")
    hour_columns = {hour: f"{hour:02d}-{hour+1:02d}시간대" for hour in range(6, 24)}
    required = {"수송일자", "호선", "역명", "승하차구분", *hour_columns.values()}
    if not reader.fieldnames or not required <= set(reader.fieldnames):
        raise ValueError("공식 파일의 시간대별 열을 찾을 수 없습니다.")
    counts = {"승차": {}, "하차": {}}
    for row in reader:
        kind = row["승하차구분"]
        if row["호선"] != "1호선" or row["역명"] != "서울역" or kind not in counts:
            continue
        try:
            day = date.fromisoformat(row["수송일자"].strip())
        except (AttributeError, ValueError):
            continue
        for hour, column in hour_columns.items():
            count = _nonnegative_int(row[column])
            if count is not None:
                counts[kind][day, hour] = count
    if not all(counts.values()):
        raise ValueError("서울역 1호선 승차·하차 자료를 찾을 수 없습니다.")
    return counts


def fetch_subway_hourly():
    """공식 카탈로그에서 가장 최근 날짜로 표시된 공개 CSV를 자동으로 받습니다."""
    try:
        listing = requests.get(SUBWAY_HOURLY_CATALOG, timeout=(4, 9))
        listing.raise_for_status()
        files = re.findall(
            r'<span title="[^"]*?(\d{8})\.csv"[^>]*?downloadFile\(\x27(\d+)\x27\)',
            listing.text,
            flags=re.IGNORECASE,
        )
        if not files:
            raise ValueError("공식 카탈로그에 날짜가 표시된 파일이 없습니다.")
        _, sequence = max(files)
        with requests.post(
            "https://datafile.seoul.go.kr/bigfile/iot/inf/nio_download.do",
            params={"useCache": "false"},
            data={"infId": "OA-12921", "infSeq": "1", "seq": sequence, "seqNo": ""},
            headers={"Referer": SUBWAY_HOURLY_CATALOG},
            timeout=(5, 24),
            stream=True,
        ) as response:
            response.raise_for_status()
            raw = bytearray()
            for chunk in response.iter_content(256 * 1024):
                raw.extend(chunk)
                if len(raw) > 64 * 1024 * 1024:
                    raise ValueError("공식 파일 크기가 조회 한도를 넘었습니다.")
        return parse_subway_hourly(raw)
    except (requests.RequestException, ValueError):
        raise LiveDataError("공식 시간대별 파일을 불러오지 못했습니다.") from None


def read_subway_hourly_snapshot():
    counts = {"승차": {}, "하차": {}}
    if SUBWAY_HOURLY_SNAPSHOT.is_file():
        with SUBWAY_HOURLY_SNAPSHOT.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                key = date.fromisoformat(row["날짜"]), int(row["시간"])
                for kind, series in counts.items():
                    if row[kind] != "":
                        series[key] = int(row[kind])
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
