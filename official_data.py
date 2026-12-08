"""공개 승하차 자료와 사용자가 가져온 집계 자료를 비교합니다."""

import calendar
import csv
import io
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import mean


SUBWAY_CATALOG = "https://data.seoul.go.kr/dataList/OA-12914/F/1/datasetView.do"
SUBWAY_OPERATOR = "https://www.seoulmetro.co.kr/"
NEMC_DASHBOARD = "https://dw.nemc.or.kr/nemcMonitoring/mainmgr/Main.do"
NEMC_BEDS = "https://www.data.go.kr/data/15000563/openapi.do"
SPATIC_DASHBOARD = "https://www.spatic.go.kr/spatic/main/index.do"
SUBWAY_SNAPSHOT = Path(__file__).resolve().parent / "data" / "seoul_station_monthly.csv"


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
