# ratelimit.py
"""Простой лимитер запросов: корзина токенов на каждый ключ.

Без внешних зависимостей и без сети. Ключ — обычно IP клиента. Задача не
защитить от распределённой атаки, а не дать одному клиенту выжить процесс.
"""
import threading
import time


class RateLimiter:
    def __init__(self, rate_per_second: float = 2.0, burst: int = 10, clock=time.monotonic):
        self.rate = max(0.001, float(rate_per_second))
        self.burst = max(1, int(burst))
        self.clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        """Разрешить запрос. Возвращает (можно, сколько секунд ждать)."""
        now = self.clock()

        with self._lock:
            tokens, last = self._buckets.get(key, (float(self.burst), now))
            tokens = min(float(self.burst), tokens + (now - last) * self.rate)

            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                return True, 0.0

            self._buckets[key] = (tokens, now)
            wait = (1.0 - tokens) / self.rate
            return False, wait

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buckets)
