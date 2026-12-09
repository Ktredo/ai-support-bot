"""Тесты метрик: счётчики, гистограмма, формат Prometheus."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import metrics  # noqa: E402


class Counters(unittest.TestCase):
    def setUp(self):
        metrics.reset()

    def tearDown(self):
        metrics.reset()

    def test_increment_and_snapshot(self):
        metrics.inc("requests_total")
        metrics.inc("requests_total")
        metrics.inc("requests_total", 3)

        counters = metrics.snapshot()["counters"]

        self.assertEqual(counters["requests_total"], 5)

    def test_labels_are_separate_series(self):
        metrics.inc("fastpath_total", result="hit")
        metrics.inc("fastpath_total", result="miss")
        metrics.inc("fastpath_total", result="miss")

        counters = metrics.snapshot()["counters"]

        self.assertEqual(counters['fastpath_total{result="hit"}'], 1)
        self.assertEqual(counters['fastpath_total{result="miss"}'], 2)

    def test_reset_clears_everything(self):
        metrics.inc("x")
        metrics.reset()

        self.assertEqual(metrics.snapshot()["counters"], {})


class Histograms(unittest.TestCase):
    def setUp(self):
        metrics.reset()

    def tearDown(self):
        metrics.reset()

    def test_counts_and_sum(self):
        metrics.observe("duration_seconds", 0.2)
        metrics.observe("duration_seconds", 0.4)

        histogram = metrics.snapshot()["histograms"]["duration_seconds"]

        self.assertEqual(histogram["count"], 2)
        self.assertAlmostEqual(histogram["sum"], 0.6)

    def test_buckets_are_cumulative(self):
        metrics.observe("duration_seconds", 0.2)

        text = metrics.render()

        self.assertIn('duration_seconds_bucket{le="0.25"} 1', text)
        self.assertIn('duration_seconds_bucket{le="0.1"} 0', text)
        self.assertIn('duration_seconds_bucket{le="+Inf"} 1', text)


class Format(unittest.TestCase):
    def setUp(self):
        metrics.reset()

    def tearDown(self):
        metrics.reset()

    def test_counter_line(self):
        metrics.inc("requests_total", endpoint="/chat", status="200")

        text = metrics.render()

        self.assertIn("# TYPE requests_total counter", text)
        self.assertIn('requests_total{endpoint="/chat",status="200"} 1', text)

    def test_labels_are_sorted(self):
        metrics.inc("x", b="2", a="1")

        self.assertIn('x{a="1",b="2"} 1', metrics.render())

    def test_empty_render(self):
        self.assertEqual(metrics.render(), "")

    def test_histogram_has_sum_and_count(self):
        metrics.observe("d", 1.5)

        text = metrics.render()

        self.assertIn("d_sum 1.5", text)
        self.assertIn("d_count 1", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
