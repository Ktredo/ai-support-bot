# auth.py
"""Проверка токена API.

Токен берётся из переменной окружения API_TOKEN. Если переменная не задана,
авторизация выключена — так удобно запускать локально, но в лог уходит
предупреждение, чтобы это не уехало в прод молча.
"""
import hmac


def check_token(header: str | None, expected: str | None) -> tuple[bool, str]:
    """Проверяет заголовок Authorization. Возвращает (можно, причина)."""
    if not expected:
        return True, "auth disabled"

    if not header:
        return False, "нет заголовка Authorization"

    parts = header.split()
    if len(parts) != 2:
        return False, "ожидается формат Bearer <token>"

    scheme, token = parts
    if scheme.lower() != "bearer":
        return False, f"неподдерживаемая схема: {scheme}"

    if hmac.compare_digest(token, expected):
        return True, ""

    return False, "неверный токен"
