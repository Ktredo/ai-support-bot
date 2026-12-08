"""Тесты разбора логов и подсчета покрытия трафика."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from traffic import (  # noqa: E402
    UNKNOWN_DAY,
    DayStats,
    parse_line,
    summarize,
    totals,
)

HIT = "2026-12-08 21:05:11 | INFO | fastpath=hit mode=bank_support score=0.83 margin=0.21"
MISS = "2026-12-08 21:05:12 | INFO | fastpath=miss mode=bank_support score=0.41 margin=0.03"
TEMPLATE = "2026-12-08 21:05:13 | INFO | template=hit id=documents mode=bank_support"
PIZZA_HIT = "2026-12-08 21:06:00 | INFO | fastpath=hit mode=pizza_guest score=1.00 margin=0.60"
NEXT_DAY = "2026-12-09 08:00:00 | INFO | fastpath=miss mode=bank_support score=0.30 margin=0.01"


class Parsing(unittest.TestCase):
    def test_fastpath_hit_is_parsed(self):
        event = parse_line(HIT)

        self.assertEqual(event.kind, "fastpath")
        self.assertEqual(event.status, "hit")
        self.assertEqual(event.mode, "bank_support")
        self.assertAlmostEqual(event.score, 0.83)
        self.assertAlmostEqual(event.margin, 0.21)
        self.assertEqual(event.date, "2026-12-08")

    def test_fastpath_miss_is_parsed(self):
        event = parse_line(MISS)

        self.assertEqual(event.status, "miss")
        self.assertAlmostEqual(event.score, 0.41)

    def test_template_hit_is_parsed(self):
        event = parse_line(TEMPLATE)

        self.assertEqual(event.kind, "template")
        self.assertEqual(event.template_id, "documents")
        self.assertEqual(event.mode, "bank_support")

    def test_unrelated_lines_are_ignored(self):
        for line in ("", "просто текст", "2026-12-08 21:00:00 | ERROR | Ошибка API", "fastpath=может"):
            self.assertIsNone(parse_line(line))

    def test_line_without_date_falls_back(self):
        event = parse_line("21:05:11 | INFO | fastpath=hit mode=bank_support score=0.9 margin=0.2")

        self.assertEqual(event.date, UNKNOWN_DAY)

    def test_bom_does_not_break_the_date(self):
        """Windows-лог может начинаться с BOM — дата должна распознаться."""
        event = parse_line("\ufeff" + HIT)

        self.assertEqual(event.date, "2026-12-08")

    def test_line_without_mode_is_still_counted(self):
        event = parse_line("2026-12-08 21:05:11 | INFO | fastpath=hit score=0.9")

        self.assertEqual(event.mode, "")
        self.assertAlmostEqual(event.score, 0.9)

    def test_line_without_score_is_counted_without_it(self):
        event = parse_line("2026-12-08 21:05:11 | INFO | fastpath=hit mode=bank_support")

        self.assertIsNone(event.score)


class Aggregation(unittest.TestCase):
    def setUp(self):
        self.days = summarize([HIT, MISS, TEMPLATE, PIZZA_HIT, NEXT_DAY])

    def test_events_are_grouped_by_day(self):
        self.assertEqual(list(self.days), ["2026-12-08", "2026-12-09"])

    def test_fastpath_counts(self):
        first = self.days["2026-12-08"]

        self.assertEqual(first.total, 3)
        self.assertEqual(first.fast_hits, 2)
        self.assertEqual(first.template_hits, 1)

    def test_answered_without_model(self):
        first = self.days["2026-12-08"]

        self.assertEqual(first.answered_without_model, 3)
        self.assertAlmostEqual(first.coverage, 1.0)

    def test_coverage_is_fraction_of_requests(self):
        total = totals(self.days)

        self.assertEqual(total.total, 4)
        self.assertEqual(total.answered_without_model, 3)
        self.assertAlmostEqual(total.coverage, 0.75)

    def test_average_score_uses_only_hits_with_score(self):
        total = totals(self.days)

        self.assertAlmostEqual(total.avg_score, (0.83 + 1.00) / 2)

    def test_mode_filter(self):
        pizza = summarize([HIT, MISS, TEMPLATE, PIZZA_HIT, NEXT_DAY], mode="pizza_guest")

        self.assertEqual(list(pizza), ["2026-12-08"])
        self.assertEqual(pizza["2026-12-08"].total, 1)

    def test_unrelated_lines_do_not_affect_totals(self):
        days = summarize([HIT, "", "мусор", "2026-12-08 21:00:00 | ERROR | x"])

        self.assertEqual(totals(days).total, 1)

    def test_empty_input(self):
        self.assertEqual(summarize([]), {})
        self.assertEqual(totals({}).total, 0)

    def test_template_without_fastpath_still_counts(self):
        """Шаблон может сработать только после промаха fastpath, но считаем оба."""
        days = summarize([TEMPLATE])

        self.assertEqual(days["2026-12-08"].template_hits, 1)
        self.assertEqual(days["2026-12-08"].total, 0)
        self.assertAlmostEqual(days["2026-12-08"].coverage, 0.0)


class Stats(unittest.TestCase):
    def test_empty_stats_do_not_divide_by_zero(self):
        stats = DayStats()

        self.assertEqual(stats.coverage, 0.0)
        self.assertEqual(stats.fast_rate, 0.0)
        self.assertEqual(stats.avg_score, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
