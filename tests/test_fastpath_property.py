"""Property-based тесты быстрого пути: перефразировки и отрицания.

Идея взята из PANTHEON: сгенерировать много вариантов одного и того же
вопроса и проверить инвариант, а не отдельный пример. Инвариант здесь один:

    перефразировка не может привести к другой статье базы.

Отрицание проверяется отдельно: «почему списали» и «почему не списали» —
разные вопросы, и путать их нельзя.
"""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import kb  # noqa: E402
import resolve  # noqa: E402
from resolve import decide, dice, rank, stems  # noqa: E402

# Десять способов сказать то же самое.
PARAPHRASES = [
    ("identity", lambda q: q),
    ("lower", lambda q: q.lower()),
    ("upper", lambda q: q.upper()),
    ("polite", lambda q: f"скажите пожалуйста, {q.lower()}"),
    ("podskazhite", lambda q: f"подскажите, {q.lower()}"),
    ("question_mark", lambda q: q if q.endswith("?") else q + "?"),
    ("exclaim", lambda q: q.rstrip("?") + "!!"),
    ("intro", lambda q: f"у меня вопрос: {q.lower()}"),
    ("unclear", lambda q: f"мне непонятно, {q.lower()}"),
    ("urgent", lambda q: q.rstrip("?") + " очень срочно"),
]

NEGATION_PAIRS = [
    ("почему списали деньги", "почему не списали деньги"),
    ("деньги списали", "деньги не списали"),
    ("арест сняли", "арест не сняли"),
]


def load_items():
    items = {"bank": [], "pizza": []}
    for domain, text in kb.load_chunks(str(ROOT / "knowledge_base.txt")):
        qa = kb.parse_qa(text)
        if qa and domain in items:
            items[domain].append(qa)
    return items


ITEMS = load_items()


class ParaphrasesNeverChangeTheArticle(unittest.TestCase):
    def test_every_paraphrase_stays_on_its_article(self):
        checked = 0
        for domain, pairs in ITEMS.items():
            for base_question, _ in pairs:
                for name, build in PARAPHRASES:
                    variant = build(base_question)
                    decision = decide(rank(variant, pairs))
                    checked += 1
                    if not decision.matched:
                        continue
                    with self.subTest(paraphrase=name, question=base_question[:40]):
                        self.assertEqual(
                            decision.question,
                            base_question,
                            f"перефразировка «{variant[:50]}» ушла в чужую статью",
                        )
        self.assertGreaterEqual(checked, 200, "проверка должна покрывать всю базу")

    def test_at_least_half_of_paraphrases_still_match(self):
        """Инвариант выше не должен выполняться вырожденно: через отказ на всё."""
        matched = total = 0
        for _, pairs in ITEMS.items():
            for base_question, _ in pairs:
                for _, build in PARAPHRASES:
                    total += 1
                    if decide(rank(build(base_question), pairs)).matched:
                        matched += 1

        self.assertGreater(matched / total, 0.5, f"попаданий {matched} из {total}")


class NegationChangesTheAnswer(unittest.TestCase):
    def test_negation_pair_never_shares_an_article(self):
        for positive, negative in NEGATION_PAIRS:
            positive_decision = decide(rank(positive, ITEMS["bank"]))
            negative_decision = decide(rank(negative, ITEMS["bank"]))

            if positive_decision.matched and negative_decision.matched:
                with self.subTest(pair=(positive, negative)):
                    self.assertNotEqual(
                        positive_decision.question,
                        negative_decision.question,
                        "утверждение и отрицание получили одну и ту же статью",
                    )

    def test_negation_is_not_dropped_from_the_stems(self):
        self.assertNotEqual(
            stems("почему списали деньги"),
            stems("почему не списали деньги"),
        )
        self.assertIn("не", stems("почему не списали деньги"))

    def test_negation_is_penalised_in_similarity(self):
        same = dice("почему списали деньги", "почему списали деньги")
        opposite = dice("почему списали деньги", "почему не списали деньги")

        self.assertEqual(same, 1.0)
        self.assertLess(opposite, same * 0.9)

    def test_single_article_does_not_absorb_the_opposite_question(self):
        """Главный тест: одна статья в базе, вопрос с «не» — обязан отказ."""
        only_article = [("Почему списали деньги?", "Банк обязан списать по документу пристава.")]

        positive = decide(rank("почему списали деньги", only_article))
        negative = decide(rank("почему не списали деньги", only_article))

        self.assertTrue(positive.matched, "прямой вопрос должен попасть в статью")
        self.assertFalse(
            negative.matched,
            "вопрос с отрицанием не должен получать статью про утверждение",
        )


class PolarityStability(unittest.TestCase):
    def test_polarity_penalty_is_below_one(self):
        self.assertGreater(resolve.POLARITY_PENALTY, 0)
        self.assertLess(resolve.POLARITY_PENALTY, 1)

    def test_empty_question_never_matches(self):
        for _, pairs in ITEMS.items():
            self.assertFalse(decide(rank("", pairs)).matched)

    def test_punctuation_only_never_matches(self):
        for _, pairs in ITEMS.items():
            self.assertFalse(decide(rank("?!...", pairs)).matched)


if __name__ == "__main__":
    unittest.main(verbosity=2)
