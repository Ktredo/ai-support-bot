"""Тесты быстрого пути: ответ из базы без модели."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kb import parse_qa  # noqa: E402
from resolve import (  # noqa: E402
    MIN_MARGIN,
    MIN_SCORE,
    Candidate,
    decide,
    dice,
    rank,
    stems,
)
from tests.support import make_system  # noqa: E402

GROUNDED_ANSWER = (
    "Ограничения накладывает ФССП. Снять арест можно после постановления пристава."
)
QA = [
    ("Почему списали деньги?", "Банк обязан списать по документу пристава."),
    ("Можно ли закрыть счёт при аресте?", "Только после снятия ареста."),
    ("Сколько идёт доставка?", "От 45 до 60 минут."),
]


class ParseQa(unittest.TestCase):
    def test_parses_question_and_answer(self):
        chunk = "ВОПРОС: Почему арест?\nОТВЕТ: Ограничения ставит ФССП."

        self.assertEqual(parse_qa(chunk), ("Почему арест?", "Ограничения ставит ФССП."))

    def test_multiline_answer_is_kept(self):
        chunk = "ВОПРОС: Вопрос?\nОТВЕТ: Первая часть.\nВторая часть."

        question, answer = parse_qa(chunk)
        self.assertIn("Вторая часть", answer)

    def test_non_qa_chunk_returns_none(self):
        self.assertIsNone(parse_qa("просто абзац текста без разметки"))


class Scoring(unittest.TestCase):
    def test_identical_questions_score_one(self):
        self.assertEqual(dice("Почему арест?", "Почему арест?"), 1.0)

    def test_word_forms_are_matched(self):
        """Грубый стеммер: «закрыть» и «закрытие» — одна основа."""
        self.assertGreater(dice("закрыть счёт", "закрытие счёта"), 0.6)

    def test_unrelated_questions_score_low(self):
        self.assertLess(dice("какой курс доллара", "Сколько идёт доставка?"), 0.2)

    def test_stems_drop_service_words(self):
        self.assertEqual(stems("Почему у меня арест?"), {"поче", "арес"})


class Ranking(unittest.TestCase):
    def test_best_match_is_first(self):
        ranked = rank("Можно ли закрыть счёт при аресте?", QA)

        self.assertEqual(ranked[0].question, "Можно ли закрыть счёт при аресте?")
        self.assertEqual(ranked[0].answer, "Только после снятия ареста.")

    def test_empty_base_gives_no_candidates(self):
        self.assertEqual(rank(question="Что?", items=[]), [])


class Decision(unittest.TestCase):
    def test_confident_match_is_answered(self):
        decision = decide(rank("Сколько идёт доставка?", QA))

        self.assertTrue(decision.matched)
        self.assertEqual(decision.answer, "От 45 до 60 минут.")

    def test_low_score_refuses(self):
        decision = decide(rank("какой курс доллара сегодня", QA))

        self.assertFalse(decision.matched)
        self.assertIn("низкая уверенность", decision.reason)

    def test_ambiguous_pair_refuses(self):
        candidates = [Candidate("a", "ответ a", 0.90), Candidate("b", "ответ b", 0.85)]

        decision = decide(candidates, min_margin=0.10)

        self.assertFalse(decision.matched)
        self.assertIn("неоднозначно", decision.reason)

    def test_no_candidates_refuses(self):
        decision = decide([])

        self.assertFalse(decision.matched)
        self.assertEqual(decision.reason, "нет кандидатов")

    def test_single_candidate_has_full_margin(self):
        decision = decide([Candidate("a", "ответ", 0.99)])

        self.assertTrue(decision.matched)
        self.assertAlmostEqual(decision.margin, 0.99)

    def test_thresholds_are_sane(self):
        self.assertGreater(MIN_SCORE, 0.5)
        self.assertLess(MIN_MARGIN, MIN_SCORE)


class FastPathInPipeline(unittest.TestCase):
    """Быстрый путь обязан обходиться без единого вызова модели."""

    def test_exact_question_answers_without_model(self):
        system = make_system(answer=GROUNDED_ANSWER, qa=QA)

        search_query, client_answer, note = system.process_query(
            "u1", "bank_support", "Сколько идёт доставка?", "Нет данных"
        )

        self.assertEqual(client_answer, "От 45 до 60 минут.")
        self.assertEqual(search_query, "Сколько идёт доставка?")
        self.assertEqual(system._ask_llm.prompts, [], "модель не должна вызываться")
        self.assertEqual(system.auditor.calls, [], "аудитор тоже не нужен")
        self.assertIn("модель не вызывалась", note.lower())

    def test_unmatched_question_goes_to_model(self):
        system = make_system(answer=GROUNDED_ANSWER, qa=QA)

        system.process_query("u2", "bank_support", "какой курс доллара", "Нет данных")

        self.assertNotEqual(system._ask_llm.prompts, [], "неизвестный вопрос должен идти в модель")

    def test_fast_answer_goes_to_memory(self):
        system = make_system(answer=GROUNDED_ANSWER, qa=QA)

        system.process_query("u3", "bank_support", "Сколько идёт доставка?", "Нет данных")

        history = " ".join(system.get_memory("u3"))
        self.assertIn("45 до 60", history)


if __name__ == "__main__":
    unittest.main(verbosity=2)
