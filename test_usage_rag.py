"""외부 호출 없이 문단 검색과 답변 검증 규칙을 확인합니다."""

import json
import unittest
from unittest.mock import patch

import usage_rag as rag


class GuideTest(unittest.TestCase):
    def test_paragraphs(self):
        texts = rag.paragraphs()
        self.assertEqual(len(texts), 6)
        self.assertIn("25%", texts[1])
        self.assertIn("비교 불가", texts[2])

    @patch("usage_rag.retrieve")
    def test_empty(self, retrieve):
        with self.assertRaises(ValueError):
            rag.answer_question("   ")
        retrieve.assert_not_called()

    @patch("usage_rag.chat")
    @patch("usage_rag.retrieve")
    def test_evidence(self, retrieve, chat):
        texts = rag.paragraphs()
        retrieve.return_value = ({2: texts[1], 3: texts[2]}, "Supabase")
        for number in (2, "3"):
            body = texts[int(number) - 1]
            answer = body.split(". ")[0] + "."
            chat.return_value = json.dumps({"paragraph": number, "answer": answer})
            result, source = rag.answer_question("어떻게 판정하나요?")
            self.assertEqual(result, (answer, int(number), body))
            self.assertEqual(source, "Supabase")

        chat.return_value = '{"paragraph": 0, "answer": ""}'
        self.assertIsNone(rag.answer_question("분실물 보관 기간은?")[0])
        for number, answer in [(1, texts[0]), (2, "기준은 50%입니다."), (3, texts[1])]:
            chat.return_value = json.dumps({"paragraph": number, "answer": answer})
            with self.assertRaises(ValueError):
                rag.answer_question("변동 판정 기준은?")

    @patch.dict("os.environ", {"SUPABASE_DB_URL": ""})
    @patch("usage_rag.local_vectors", return_value=[[1, 0], [0, 1], [1, 1], [2, 1], [3, 1], [4, 1]])
    @patch("usage_rag.embedding_model")
    def test_local_search(self, model, vectors):
        model.return_value.embed_query.return_value = [0, 1]
        candidates, source = rag.retrieve("급증 기준")
        self.assertEqual(list(candidates), [2, 3, 4])
        self.assertEqual(source, "앱 내 벡터 검색")


if __name__ == "__main__":
    unittest.main()
