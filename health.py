# health.py
"""Проверка зависимостей для /health.

Оркестратору нужен честный ответ: «работает», «работает частично», «не
работает». Отдельно проверяются база знаний (обязательна) и модель
(без неё живёт только быстрый путь).
"""
import socket
from urllib.parse import urlparse

REQUIRED = ("knowledge_base",)
OPTIONAL = ("ollama",)


def tcp_check(url: str, timeout: float = 0.3) -> bool:
    """Есть ли на хосте из URL открытый порт. Без HTTP и без зависимостей."""
    if not url:
        return False

    parsed = urlparse(url if "//" in url else f"//{url}")
    host = parsed.hostname
    if not host:
        return False

    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def status_from(checks: dict[str, bool]) -> tuple[str, int]:
    """Сводит проверки в статус и HTTP-код.

    down  — нет обязательного (отвечать нечем);
    degraded — обязательное есть, но часть необязательного лежит;
    ok    — всё на месте.
    """
    if any(not checks.get(name, False) for name in REQUIRED):
        return "down", 503
    if any(not checks.get(name, True) for name in OPTIONAL):
        return "degraded", 200
    return "ok", 200
