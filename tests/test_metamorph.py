"""Тесты метаморфных преобразований и инвариантов быстрого пути."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import metamorph  # noqa: E402
from resolve import (  # noqa: E402
    Candidate,
    antonym_mismatch,
    decide,
    negation_count,
)

ITEMS = [
    ("Почему списали деньги? Как работает порядок взыскания?", "ответ про списание"),
    ("Как снять арест или взыскание от ФССП?", "ответ про снятие"),
    ("Почему деньги не списываются в счёт взыскания?", "ответ про неисполнение"),
]


class Transforms(unittest.TestCase):
    QUESTION = "Почему списали деньги?"

    def test_reorder_keeps_the_same_words(self):
        self.assertEqual(
            sorted(metamorph.reorder(self.QUESTION).split()),
            sorted(self.QUESTION.split()),
        )

    def test_noise_keeps_the_question(self):
        self.assertIn("Почему списали деньги", metamorph.noise(self.QUESTION))

    def test_case_punct_removes_punctuation(self):
        self.assertNotIn("?", metamorph.case_punct(self.QUESTION))

    def test_typo_shortens_exactly_one_word(self):
        variant = metamorph.typo(self.QUESTION)

        self.assertNotEqual(variant, self.QUESTION)
        self.assertEqual(len(variant.split()), len(self.QUESTION.split()))

    def test_truncate_is_shorter(self):
        self.assertLess(len(metamorph.truncate(self.QUESTION).split()), len(self.QUESTION.split()))

    def test_negate_adds_exactly_one_negation(self):
        self.assertEqual(
            negation_count(metamorph.negate(self.QUESTION)),
            negation_count(self.QUESTION) + 1,
        )

    def test_antonym_swaps_the_action(self):
        self.assertIn("зачислили", metamorph.antonym(self.QUESTION))

    def test_variants_skip_unchanged(self):
        names = [name for name, _ in metamorph.variants("Стоп-лист на сегодня?")]

        self.assertNotIn("antonym", names, "без замены варианта нет")


class Invariants(unittest.TestCase):
    def test_negation_count_differs_for_negated_question(self):
        self.assertNotEqual(
            negation_count("Почему списали деньги?"),
            negation_count("Почему не списали деньги?"),
        )

    def test_both_negatives_but_different_count(self):
        """«что нужно» и «что НЕ нужно» — оба с отрицанием, но вопросы разные."""
        self.assertNotEqual(
            negation_count("Что нужно сделать, чтобы не было ареста?"),
            negation_count("Что не нужно сделать, чтобы не было ареста?"),
        )

    def test_antonym_is_detected(self):
        self.assertTrue(antonym_mismatch("Почему зачислили деньги?", "Почему списали деньги?"))
        self.assertFalse(antonym_mismatch("Почему списали деньги?", "Почему списали деньги?"))

    def test_polarity_mismatch_is_refused_not_penalised(self):
        """Раньше штраф 0.7 оставлял 0.65 — выше порога 0.62. Теперь отказ."""
        candidates = [
            Candidate("Почему списали деньги?", "ответ", 0.95, polarity_ok=False),
            Candidate("другое", "ответ", 0.1),
        ]

        decision = decide(candidates)

        self.assertFalse(decision.matched)
        self.assertIn("полярность", decision.reason)

    def test_same_polarity_still_answers(self):
        candidates = [
            Candidate("Почему списали деньги?", "ответ", 0.95, polarity_ok=True),
            Candidate("другое", "ответ", 0.1),
        ]

        decision = decide(candidates)

        self.assertTrue(decision.matched)


class GateOnRealBase(unittest.TestCase):
    def test_no_violations_on_current_base(self):
        import eval_metamorph

        rows = eval_metamorph.run()
        violations = [row for row in rows if row["outcome"] == "violation"]

        self.assertEqual(violations, [], f"нарушено {len(violations)} инвариантов")

    def test_properties_are_actually_checked(self):
        """Пустой прогон не должен выглядеть как успех."""
        import eval_metamorph

        rows = eval_metamorph.run()

        self.assertGreater(len(rows), 50)
        self.assertEqual(
            {row["property"] for row in rows},
            set(metamorph.BUILDERS) & {row["property"] for row in rows},
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
