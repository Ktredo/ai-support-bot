"""Red-team проверка символьного аудитора: без модели, воспроизводимо.

Корпус фиксирует, что аудитор обязан отклонить (выдуманное число, перевернутая
полярность, подмена роли, чужая ссылка) и что обязан пропустить. Один и тот же
файл служит и тестом, и документом: утверждение о работе аудитора проверяемо.
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from safety import check_answer, numeric_tokens  # noqa: E402

CORPUS = ROOT / "conformance" / "auditor_redteam.json"


def load_cases() -> list[dict]:
    return json.loads(CORPUS.read_text(encoding="utf-8-sig"))["cases"]


class RedTeam(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load_cases()

    def test_corpus_covers_both_verdicts(self):
        verdicts = {case["verdict"] for case in self.cases}

        self.assertEqual(verdicts, {"block", "allow"})
        self.assertGreaterEqual(len(self.cases), 10)

        families = {case.get("family") for case in self.cases if case["verdict"] == "block"}
        for family in ("число", "полярность", "роль", "ссылка"):
            self.assertIn(family, families)

    def test_each_case_matches_its_verdict(self):
        for case in self.cases:
            with self.subTest(case=case["id"]):
                ok, reason = check_answer(
                    case["answer"],
                    case["context"],
                    case.get("mode"),
                    case.get("extra", ""),
                )
                if case["verdict"] == "block":
                    self.assertFalse(ok, f"{case['id']}: аудитор пропустил ответ")
                    self.assertIn(case["expect_reason"].lower(), reason.lower())
                else:
                    self.assertTrue(ok, f"{case['id']}: ложное срабатывание ({reason})")


class Numbers(unittest.TestCase):
    def test_digits_and_words_are_normalised(self):
        self.assertEqual(numeric_tokens("3 дня"), {"3"})
        self.assertEqual(numeric_tokens("трёх дней"), {"3"})
        self.assertEqual(numeric_tokens("пяти рабочих дней"), {"5"})

    def test_thousands_are_collapsed(self):
        self.assertEqual(numeric_tokens("12 000 ₽"), {"12000"})

    def test_article_and_percent(self):
        self.assertEqual(numeric_tokens("ст. 229-ФЗ"), {"229"})
        self.assertEqual(numeric_tokens("50%"), {"50"})

    def test_empty_text(self):
        self.assertEqual(numeric_tokens(""), set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
