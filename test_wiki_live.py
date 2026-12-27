"""명시적으로 실행할 때만 앱 화면을 통해 실제 Solar 도구 호출을 검사합니다."""

import json
import logging
from datetime import datetime
from pathlib import Path

from streamlit.testing.v1 import AppTest


def run():
    logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").setLevel(logging.ERROR)
    root = Path(__file__).resolve().parent
    cases = [
        ("인사", "안녕하세요", None),
        ("SQL 공통 요건", "수집한 5개 공고에서 공통으로 요구하는 SQL 역량은 무엇인가요?", True),
        ("Python/R 요구·우대", "토스뱅크와 토스증권의 Python/R 요구 수준은 어떻게 다른가요?", True),
        ("근거 없는 연봉", "각 공고의 연봉 범위는 얼마인가요?", False),
    ]
    results = []
    for title, question, expected in cases:
        screen = AppTest.from_file(str(root / "app.py"), default_timeout=120)
        screen.query_params["view"] = "채용 공고 위키 질문"
        screen.run()
        screen.text_input[0].set_value(question)
        screen.button[0].click().run()
        result = screen.session_state["job_wiki_answer"] if "job_wiki_answer" in screen.session_state else None
        passed = not screen.exception and result is not None and result["found"] is expected
        if result is not None:
            passed = passed and (bool(result["tools"]) if expected is not None else not result["tools"])
            if expected:
                passed = passed and bool(result["references"])
            if expected is False:
                passed = passed and not result["references"]
            if title == "SQL 공통 요건":
                ids = {item for reference in result["references"] for item in reference["source_ids"]}
                passed = passed and ids == {f"note-{number:02d}" for number in range(1, 6)}
            if title == "Python/R 요구·우대":
                passed = passed and "요구" in result["answer"] and "우대" in result["answer"]
        row = {"case": title, "passed": bool(passed), "result": result,
               "warnings": [item.value for item in screen.warning]}
        results.append(row)
        print(json.dumps({"사례": title, "통과": bool(passed), "도구": result["tools"] if result else [],
                          "참고 문서": [item["file"] for item in result["references"]] if result else []}, ensure_ascii=False), flush=True)
    report = {"실행 시각": datetime.now().astimezone().isoformat(timespec="seconds"),
              "방식": "실제 Solar API와 Streamlit AppTest", "cases": results}
    (root / "wiki_live_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return all(item["passed"] for item in results)


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
