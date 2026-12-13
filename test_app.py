"""requirements.md의 비어 있지 않은 사례를 Solar로 실행·판정합니다."""

import ast
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from analysis_result import CauseAnalysis
from solar import invoke_solar

ROOT = Path(__file__).resolve().parent
REQUIREMENTS_PATH = ROOT / "requirements.md"
APP_PATH = ROOT / "app.py"
LOG_PATH = ROOT / "test_log.md"


class TestRunnerError(Exception):
    """테스트 입력이나 app.py 함수 추출이 불가능할 때 사용합니다."""


def read_cases():
    """requirements.md의 테스트 표를 읽고 빈 입력 사례는 제외합니다."""
    cases = []
    in_table = False
    pattern = re.compile(r"^\|\s*(\d+)\.\s*(.*?)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|$")

    for line in REQUIREMENTS_PATH.read_text(encoding="utf-8").splitlines():
        if line.startswith("| 번호 | 입력 | 확인할 점 |"):
            in_table = True
            continue
        if in_table and line.startswith("|---|"):
            continue
        if in_table and not line.startswith("|"):
            break
        if not in_table:
            continue

        match = pattern.match(line)
        if not match:
            continue
        number, title, test_input, check_point = match.groups()
        if number == "3" or "빈 입력" in title:
            continue
        cases.append({
            "number": number,
            "title": title,
            "input": test_input.strip(),
            "check": check_point.strip(),
        })

    if not cases:
        raise TestRunnerError("requirements.md에서 빈 입력을 제외한 테스트 사례를 찾지 못했습니다.")
    return cases


def load_app_feature(feature_name):
    """app.py의 파서·기능 함수만 컴파일해 화면·dotenv 코드를 실행하지 않습니다."""
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"), filename=str(APP_PATH))
    wanted_constants = {"SYSTEM_PROMPT", "MODEL", "TEMPERATURE", "MAX_TOKENS"}
    wanted_functions = {"parse_usage_data", feature_name}
    selected = []

    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = {target.id for target in node.targets if isinstance(target, ast.Name)}
            if names & wanted_constants:
                selected.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in wanted_constants:
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_functions:
            selected.append(node)

    if not any(isinstance(node, ast.FunctionDef) and node.name == feature_name for node in selected):
        return None

    namespace = {"CauseAnalysis": CauseAnalysis, "invoke_solar": invoke_solar, "json": json, "re": re}
    code = compile(ast.Module(body=selected, type_ignores=[]), str(APP_PATH), "exec")
    exec(code, namespace)
    return namespace


def evaluate_answer(case, answer, model):
    if isinstance(answer, CauseAnalysis):
        answer = answer.model_dump_json()
    messages = [
        {
            "role": "system",
            "content": (
                "너는 테스트 결과 판정자다. 입력과 앱 답변만 근거로 확인할 점을 평가한다. "
                "충족하면 예, 아니면 아니요로 판정하고, 근거는 한 줄만 쓴다. "
                "입력에 없는 사실을 추측하지 않는다. 다음 두 줄 형식을 지킨다:\n"
                "판정: 예 또는 아니요\n근거: 짧은 근거 한 줄"
            ),
        },
        {
            "role": "user",
            "content": (
                f"확인할 점: {case['check']}\n\n"
                f"테스트 입력: {case['input']}\n\n"
                f"app.py 함수의 답변:\n{answer}"
            ),
        },
    ]
    raw = invoke_solar(messages, model=model, temperature=0.0, max_tokens=300)
    verdict_match = re.search(r"판정\s*[:：]\s*(예|아니요)", raw)
    reason_match = re.search(r"근거\s*[:：]\s*(.*)", raw)
    if not verdict_match:
        return "아니요", "Solar 판정 응답에서 예 또는 아니요를 확인하지 못했습니다."
    reason = reason_match.group(1).strip() if reason_match else "Solar가 근거를 제공하지 않았습니다."
    reason = " ".join(reason.split())
    return verdict_match.group(1), reason


def split_usage_and_memo(case_input):
    match = re.search(r"\s*참고 메모\s*[:：]\s*", case_input)
    if not match:
        return case_input.strip(), ""
    return case_input[:match.start()].strip(), case_input[match.end():].strip()


def make_anomaly_text(date, actual, baseline):
    rows = []
    for hour in sorted(actual):
        reference = baseline[hour]
        if reference == 0:
            continue
        change_pct = (actual[hour] - reference) / reference * 100
        if change_pct >= 25:
            direction = "급증"
        elif change_pct <= -25:
            direction = "급감"
        else:
            continue
        rows.append(
            f"{date} {hour:02d}:00: 실제 {actual[hour]}건, "
            f"비교 기준 {reference}건 ({direction})"
        )
    return "\n".join(rows)


def markdown_cell(value):
    return " ".join(str(value).replace("|", "\\|").split())


def render_table(rows):
    lines = [
        "| 번호 | 입력 | 확인할 점 | 판정 | 근거 |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {number} | {input} | {check} | {verdict} | {reason} |".format(
                number=markdown_cell(row["number"]),
                input=markdown_cell(row["input"]),
                check=markdown_cell(row["check"]),
                verdict=markdown_cell(row["verdict"]),
                reason=markdown_cell(row["reason"]),
            )
        )
    return "\n".join(lines)


def main():
    cases = read_cases()
    now = datetime.now(ZoneInfo("Asia/Seoul"))
    timestamp = now.strftime("%Y-%m-%d %H:%M:%S KST")
    load_dotenv(ROOT / ".env", override=False)
    has_api_key = bool(os.getenv("UPSTAGE_API_KEY"))
    results = []
    app_namespaces = {}

    for case in cases:
        feature_name = "feature_1" if case["number"] == "1" else "feature_2"
        if feature_name not in app_namespaces:
            app_namespaces[feature_name] = load_app_feature(feature_name)
        namespace = app_namespaces[feature_name]

        if namespace is None:
            results.append({
                **case,
                "verdict": "아니요",
                "reason": f"app.py에 {feature_name} 함수가 없어 답변을 생성할 수 없습니다.",
            })
            continue
        if case["number"] == "4":
            # 주제 외 입력은 핵심 기능 2에 메모로 직접 넣어 근거 없는 가설을 만들지 않는지 확인합니다.
            memo, anomalies = case["input"], ""
        else:
            usage_text, memo = split_usage_and_memo(case["input"])
            try:
                date, actual, baseline = namespace["parse_usage_data"](usage_text)
                anomalies = make_anomaly_text(date, actual, baseline)
            except ValueError:
                results.append({
                    **case,
                    "verdict": "아니요",
                    "reason": "테스트 입력을 app.py의 시계열 데이터 형식으로 읽지 못했습니다.",
                })
                continue
        answer = None

        if not has_api_key:
            results.append({
                **case,
                "verdict": "미실행",
                "reason": "환경변수와 프로젝트의 .env에 키 설정이 없어 Solar 판정을 요청하지 못했습니다.",
            })
            continue

        try:
            if case["number"] == "4":
                answer = namespace[feature_name](memo, anomalies)
            elif answer is None:
                if not anomalies:
                    answer = "비교 기준 대비 25% 이상 급증하거나 급감한 시간대가 없습니다."
                elif not memo:
                    answer = "큰 변동 구간은 찾았습니다. 원인 가설을 살펴보려면 참고 메모도 입력해 주세요."
                else:
                    answer = namespace[feature_name](memo, anomalies)
            if not answer:
                results.append({
                    **case,
                    "verdict": "아니요",
                    "reason": "앱 기능 함수가 비어 있는 답변을 반환했습니다.",
                })
                continue
            verdict, reason = evaluate_answer(case, answer, namespace["MODEL"])
            results.append({**case, "verdict": verdict, "reason": reason})
        except Exception as error:
            results.append({
                **case,
                "verdict": "오류",
                "reason": f"Solar 처리 중 {type(error).__name__} 오류가 발생했습니다.",
            })

    table = render_table(results)
    print(f"실행 일시: {timestamp}")
    if not has_api_key:
        print("안내: 환경변수 또는 프로젝트의 .env에서 UPSTAGE_API_KEY를 설정해 주세요.")
    print(table)

    with LOG_PATH.open("a", encoding="utf-8", newline="") as log_file:
        log_file.write(f"\n\n## 실행 결과 — {timestamp}\n\n{table}\n")

    return 2 if any(row["verdict"] in {"미실행", "오류"} for row in results) else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, SyntaxError, TestRunnerError) as error:
        print(f"테스트 스크립트 오류: {error}", file=sys.stderr)
        sys.exit(1)
