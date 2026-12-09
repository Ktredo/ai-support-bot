"""Тесты лимитера, авторизации, кэша ответов и health."""
import socket
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import auth  # noqa: E402
import cache  # noqa: E402
import health  # noqa: E402
from ratelimit import RateLimiter  # noqa: E402


class Clock:
    """Управляемые часы: без sleep тесты идут мгновенно."""

    def __init__(self, start=0.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class RateLimiterTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()

    def test_burst_is_allowed_then_denied(self):
        limiter = RateLimiter(rate_per_second=1.0, burst=3, clock=self.clock)

        results = [limiter.allow("client")[0] for _ in range(4)]

        self.assertEqual(results, [True, True, True, False])

    def test_refill_after_time(self):
        limiter = RateLimiter(rate_per_second=1.0, burst=1, clock=self.clock)
        limiter.allow("client")

        self.assertFalse(limiter.allow("client")[0])
        self.clock.advance(1.1)
        self.assertTrue(limiter.allow("client")[0])

    def test_clients_are_independent(self):
        limiter = RateLimiter(rate_per_second=1.0, burst=1, clock=self.clock)
        limiter.allow("a")

        self.assertTrue(limiter.allow("b")[0])
        self.assertFalse(limiter.allow("a")[0])

    def test_wait_time_is_reported(self):
        limiter = RateLimiter(rate_per_second=2.0, burst=1, clock=self.clock)
        limiter.allow("a")

        allowed, wait = limiter.allow("a")

        self.assertFalse(allowed)
        self.assertAlmostEqual(wait, 0.5, places=3)

    def test_reset_clears_keys(self):
        limiter = RateLimiter(rate_per_second=1.0, burst=1, clock=self.clock)
        limiter.allow("a")
        limiter.reset()

        self.assertTrue(limiter.allow("a")[0])


class AuthTest(unittest.TestCase):
    def test_no_expected_token_means_open(self):
        self.assertEqual(auth.check_token(None, ""), (True, "auth disabled"))

    def test_valid_bearer(self):
        self.assertEqual(auth.check_token("Bearer secret", "secret"), (True, ""))

    def test_missing_header(self):
        ok, reason = auth.check_token(None, "secret")

        self.assertFalse(ok)
        self.assertIn("Authorization", reason)

    def test_wrong_token(self):
        ok, _ = auth.check_token("Bearer nope", "secret")

        self.assertFalse(ok)

    def test_wrong_scheme(self):
        ok, reason = auth.check_token("Basic secret", "secret")

        self.assertFalse(ok)
        self.assertIn("схема", reason)

    def test_malformed_header(self):
        ok, _ = auth.check_token("Bearer", "secret")

        self.assertFalse(ok)


class CacheTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()

    def test_key_normalises_question(self):
        first = cache.make_key("Почему списали?", "bank_support", "v1")
        second = cache.make_key("почему   списали!", "bank_support", "v1")

        self.assertEqual(first, second)

    def test_key_depends_on_mode_and_version(self):
        base = cache.make_key("вопрос", "bank_support", "v1")

        self.assertNotEqual(base, cache.make_key("вопрос", "pizza_guest", "v1"))
        self.assertNotEqual(base, cache.make_key("вопрос", "bank_support", "v2"))

    def test_put_and_get(self):
        store = cache.AnswerCache(clock=self.clock)
        store.put("k", ("q", "a", "n"))

        self.assertEqual(store.get("k"), ("q", "a", "n"))

    def test_missing_key(self):
        self.assertIsNone(cache.AnswerCache(clock=self.clock).get("nope"))

    def test_ttl_expires(self):
        store = cache.AnswerCache(ttl_seconds=10, clock=self.clock)
        store.put("k", ("a",))

        self.clock.advance(11)

        self.assertIsNone(store.get("k"))

    def test_maxsize_drops_oldest(self):
        store = cache.AnswerCache(maxsize=2, clock=self.clock)
        store.put("a", (1,))
        self.clock.advance(1)
        store.put("b", (2,))
        self.clock.advance(1)
        store.put("c", (3,))

        self.assertIsNone(store.get("a"))
        self.assertIsNotNone(store.get("c"))


class HealthTest(unittest.TestCase):
    def test_all_ok(self):
        self.assertEqual(health.status_from({"knowledge_base": True, "ollama": True}), ("ok", 200))

    def test_model_down_is_degraded(self):
        """Без модели живёт быстрый путь, поэтому не down."""
        self.assertEqual(
            health.status_from({"knowledge_base": True, "ollama": False}), ("degraded", 200)
        )

    def test_no_base_is_down(self):
        self.assertEqual(
            health.status_from({"knowledge_base": False, "ollama": True}), ("down", 503)
        )

    def test_tcp_check_on_open_port(self):
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        try:
            self.assertTrue(health.tcp_check(f"http://127.0.0.1:{port}/api/generate"))
        finally:
            server.close()

    def test_tcp_check_on_closed_port(self):
        self.assertFalse(health.tcp_check("http://127.0.0.1:1/api/generate", timeout=0.2))

    def test_tcp_check_without_host(self):
        self.assertFalse(health.tcp_check(""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
