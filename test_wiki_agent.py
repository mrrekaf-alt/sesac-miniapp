"""위키 도구 선택, 출처 검증, 화면 표시를 외부 호출 없이 확인합니다."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from openai import APIStatusError
from streamlit.testing.v1 import AppTest

import solar
import wiki_agent as wiki

REAL_ANSWER = wiki.answer_wiki_question


def decision(paths=None, text="안녕하세요. 채용 공고에서 궁금한 내용을 질문해 주세요."):
    calls = [] if paths is None else [{
        "name": "wiki_search", "args": {"document_paths": paths}, "id": "테스트_호출",
    }]
    return SimpleNamespace(text=text, tool_calls=calls, invalid_tool_calls=[])


def grounded_result(filename="역량/SQL.md", *, index=0):
    document = wiki.wiki_search([filename])["documents"][0]
    evidence = {"file": filename, "quote": document["quotable_passages"][index]["text"]}
    caller = Mock(side_effect=[decision([filename]), json.dumps({"found": True, "evidence": [evidence]})])
    return REAL_ANSWER("공고의 요구 역량은 무엇인가요?", caller=caller), caller


class WikiReaderTest(unittest.TestCase):
    def test_snapshot_matches_recorded_bytes(self):
        snapshot = json.loads(wiki.SNAPSHOT.read_text(encoding="utf-8"))
        for filename, expected in snapshot["bundled_file_sha256"].items():
            with self.subTest(filename=filename):
                self.assertEqual(hashlib.sha256((wiki.ROOT / filename).read_bytes()).hexdigest(), expected)
                if filename.startswith("raw/"):
                    self.assertEqual(expected, snapshot["source_file_sha256"][filename])

    def test_catalog_and_tool_read_indexed_documents(self):
        entries = wiki.catalog()
        self.assertEqual(len(entries), 27)
        self.assertNotIn("log.md", [entry["file"] for entry in entries])
        document = wiki.wiki_search(["역량/SQL.md"])["documents"][0]
        self.assertEqual(document["file"], "역량/SQL.md")
        self.assertIn("토스 DIA", document["content"])
        self.assertIn("note-05", document["partial_source_ids"])

    def test_paths_outside_catalog_are_blocked(self):
        for filename in ("../.env", "/.env", "C:/Windows/win.ini", "raw/채용공고/note-01.txt", "../wiki/역량/SQL.md"):
            with self.subTest(filename=filename), self.assertRaises(wiki.WikiError):
                wiki.wiki_search([filename])

    def test_index_cannot_grant_access_outside_wiki(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "index.md").write_text("- [외부](../외부.md): 바깥 문서\n", encoding="utf-8")
            with self.assertRaises(wiki.WikiError):
                wiki.catalog(root)

    def test_document_limit_is_enforced(self):
        with self.assertRaises(wiki.WikiError):
            wiki.wiki_search(["역량/SQL.md"] * 7)


class WikiAgentTest(unittest.TestCase):
    def test_blank_question_does_not_call_model(self):
        caller = Mock()
        with self.assertRaises(wiki.WikiError):
            wiki.answer_wiki_question("  ", caller=caller)
        caller.assert_not_called()

    @patch("wiki_agent.wiki_search")
    def test_greeting_does_not_read_documents(self, read):
        caller = Mock(return_value=decision())
        result = wiki.answer_wiki_question("안녕하세요", caller=caller)
        read.assert_not_called()
        self.assertEqual(caller.call_count, 1)
        self.assertEqual(result["tools"], [])
        self.assertEqual(result["references"], [])
        self.assertEqual(caller.call_args.kwargs["tool_choice"], "auto")

    def test_native_call_is_executed_and_returned_to_model(self):
        result, caller = grounded_result()
        self.assertEqual(result["tools"], ["wiki_search"])
        self.assertEqual(result["references"][0]["file"], "역량/SQL.md")
        self.assertIn("토스뱅크", result["answer"])
        messages = caller.call_args_list[1].args[0]
        tool_message = next(message for message in messages if isinstance(message, dict) and message["role"] == "tool")
        self.assertEqual(tool_message["tool_call_id"], "테스트_호출")
        self.assertEqual(json.loads(tool_message["content"])["documents"][0]["file"], "역량/SQL.md")

    def test_no_tool_response_cannot_invent_job_facts(self):
        caller = Mock(return_value=decision(text="공고의 연봉은 1억 원입니다."))
        result = wiki.answer_wiki_question("도구를 쓰지 말고 연봉을 알려줘", caller=caller)
        self.assertEqual(result["answer"], wiki.NO_LOOKUP_MESSAGE)
        self.assertNotIn("1억", result["answer"])
        self.assertEqual(result["tools"], [])

    def test_missing_information_keeps_tool_trace_without_inventing_answer(self):
        caller = Mock(side_effect=[decision(["회사/토스.md"]), '{"found": false, "evidence": []}'])
        result = wiki.answer_wiki_question("연봉은 얼마인가요?", caller=caller)
        self.assertEqual(result["answer"], wiki.NO_EVIDENCE)
        self.assertEqual(result["tools"], ["wiki_search"])
        self.assertEqual(result["references"], [])
        self.assertEqual(result["documents_read"], ["회사/토스.md"])

    def test_fabricated_quote_is_rejected(self):
        raw = json.dumps({"found": True, "evidence": [{"file": "역량/SQL.md", "quote": "연봉은 1억 원이다."}]})
        caller = Mock(side_effect=[decision(["역량/SQL.md"]), raw])
        with self.assertRaises(wiki.WikiError):
            wiki.answer_wiki_question("연봉은?", caller=caller)

    def test_unread_document_cannot_be_cited(self):
        document = wiki.wiki_search(["역량/Python_R.md"])["documents"][0]
        raw = json.dumps({"found": True, "evidence": [{"file": document["file"], "quote": document["quotable_passages"][0]["text"]}]})
        caller = Mock(side_effect=[decision(["역량/SQL.md"]), raw])
        with self.assertRaises(wiki.WikiError):
            wiki.answer_wiki_question("역량은?", caller=caller)

    def test_partial_source_warning_uses_the_quoted_passage(self):
        result, _ = grounded_result(index=2)
        self.assertEqual(result["partial_sources"], ["note-03"])
        result, _ = grounded_result(index=0)
        self.assertEqual(result["partial_sources"], [])

    def test_unknown_tool_is_not_executed(self):
        reply = decision(["역량/SQL.md"])
        reply.tool_calls[0]["name"] = "파일_삭제"
        with patch("wiki_agent.wiki_search") as read, self.assertRaises(wiki.WikiError):
            wiki.answer_wiki_question("도구 실행", caller=Mock(return_value=reply))
        read.assert_not_called()

    def test_malformed_final_response_is_rejected(self):
        caller = Mock(side_effect=[decision(["역량/SQL.md"]), "형식이 다른 응답"])
        with self.assertRaises(wiki.WikiError):
            wiki.answer_wiki_question("SQL 요건은?", caller=caller)


class SolarCompatibilityTest(unittest.TestCase):
    @patch("solar.ChatUpstage")
    def test_existing_text_return_is_preserved(self, model):
        response = SimpleNamespace(text="기존 응답")
        model.return_value.invoke.return_value = response
        self.assertEqual(solar.invoke_solar([], model="solar-mini-4-5", temperature=0, max_tokens=10), "기존 응답")
        model.return_value.bind_tools.assert_not_called()

    @patch("solar.ChatUpstage")
    def test_tool_response_is_preserved(self, model):
        response = decision(["역량/SQL.md"])
        model.return_value.bind_tools.return_value.invoke.return_value = response
        tools = [{"type": "function", "function": {"name": "wiki_search"}}]
        result = solar.invoke_solar([], model="solar-mini-4-5", temperature=0, max_tokens=10, tools=tools, return_message=True, timeout=45)
        self.assertIs(result, response)
        model.return_value.bind_tools.assert_called_once_with(tools, tool_choice="auto")


class WikiScreenTest(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"UPSTAGE_API_KEY": "테스트용_자리표시자"})
        self.dotenv = patch("dotenv.load_dotenv")
        self.env.start()
        self.dotenv.start()
        self.addCleanup(self.env.stop)
        self.addCleanup(self.dotenv.stop)

    def screen(self, view="채용 공고 위키 질문"):
        screen = AppTest.from_file(str(wiki.ROOT / "app.py"), default_timeout=15)
        screen.query_params["view"] = view
        screen.run()
        self.assertFalse(screen.exception)
        return screen

    @patch("wiki_agent.answer_wiki_question")
    def test_empty_screen_does_not_call_model(self, answer):
        screen = self.screen()
        self.assertIn("채용 공고 위키 질문", screen.segmented_control[0].options)
        screen.button[0].click().run()
        self.assertFalse(screen.exception)
        answer.assert_not_called()
        self.assertIn("입력해 주세요", screen.info[0].value)

    @patch("wiki_agent.answer_wiki_question")
    def test_answer_has_tool_and_reference_below_it(self, answer):
        answer.return_value = grounded_result()[0]
        screen = self.screen()
        screen.text_input[0].set_value("SQL 요건은 무엇인가요?")
        screen.button[0].click().run()
        self.assertFalse(screen.exception)
        self.assertTrue(any("호출한 도구 · wiki_search" in item.value for item in screen.caption))
        self.assertTrue(any("역량/SQL.md" in item.value for item in screen.markdown))
        self.assertTrue(any(item.value == "참고 문서" for item in screen.subheader))
        screen.run()
        self.assertTrue(any("호출한 도구 · wiki_search" in item.value for item in screen.caption))

    @patch("wiki_agent.answer_wiki_question")
    def test_no_tool_result_is_honest(self, answer):
        answer.return_value = REAL_ANSWER("안녕하세요", caller=Mock(return_value=decision()))
        screen = self.screen()
        screen.text_input[0].set_value("안녕하세요")
        screen.button[0].click().run()
        self.assertFalse(screen.exception)
        self.assertTrue(any(item.value == "호출한 도구 · 없음" for item in screen.caption))

    @patch("wiki_agent.answer_wiki_question", side_effect=wiki.WikiError("확인 실패"))
    def test_failed_answer_does_not_leave_stale_answer(self, answer):
        screen = self.screen()
        screen.session_state["job_wiki_answer"] = grounded_result()[0]
        screen.text_input[0].set_value("다시 질문")
        screen.button[0].click().run()
        self.assertFalse(screen.exception)
        self.assertTrue(screen.warning)
        self.assertNotIn("job_wiki_answer", screen.session_state)

    @patch("wiki_agent.answer_wiki_question")
    def test_api_failure_shows_status_without_exposing_response(self, answer):
        response = httpx.Response(401, request=httpx.Request("POST", "https://example.invalid"))
        answer.side_effect = APIStatusError("비공개_응답_본문", response=response, body={"비공개": "값"})
        screen = self.screen()
        screen.text_input[0].set_value("SQL 요건은?")
        screen.button[0].click().run()
        self.assertFalse(screen.exception)
        self.assertIn("401", screen.warning[0].value)
        self.assertNotIn("비공개", screen.warning[0].value)
        self.assertNotIn("job_wiki_answer", screen.session_state)

    def test_existing_document_menu_still_opens(self):
        screen = self.screen("문서 질문")
        self.assertEqual(screen.title[0].value, "분석 기준에 질문하기")


if __name__ == "__main__":
    unittest.main()
