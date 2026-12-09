# cache.py
"""Кэш готовых ответов: один и тот же вопрос не должен дважды стоить модель.

Ключ включает режим и версию базы знаний: поменялась база — кэш сам перестал
совпадать. Кэшируются только ответы первого хода диалога: если у клиента уже
есть история, тот же вопрос может требовать другого ответа.
"""
import re
import threading
import time


def normalize_question(text: str) -> str:
    """Приводит вопрос к виду, в котором совпадают «Почему списали?» и «почему списали!»."""
    words = re.findall(r"\w+", (text or "").lower())
    return " ".join(words)


def make_key(question: str, mode: str | None, version: str) -> str:
    return f"{version}|{mode or '-'}|{normalize_question(question)}"


class AnswerCache:
    def __init__(self, ttl_seconds: float = 3600.0, maxsize: int = 2000, clock=time.monotonic):
        self.ttl = float(ttl_seconds)
        self.maxsize = max(1, int(maxsize))
        self.clock = clock
        self._items: dict[str, tuple[float, tuple]] = {}
        self._lock = threading.Lock()

    def key(self, question: str, mode: str | None, version: str) -> str:
        return make_key(question, mode, version)

    def get(self, key: str):
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return None
            stored_at, value = entry
            if self.clock() - stored_at > self.ttl:
                self._items.pop(key, None)
                return None
            return value

    def put(self, key: str, value: tuple) -> None:
        with self._lock:
            if len(self._items) >= self.maxsize:
                oldest = min(self._items.items(), key=lambda item: item[1][0])[0]
                self._items.pop(oldest, None)
            self._items[key] = (self.clock(), value)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)
