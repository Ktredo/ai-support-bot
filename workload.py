# workload.py
"""Нагрузка оператора по наблюдаемым событиям.

Что разрешено использовать: оценки клиентов (CSAT), время ответа, сколько
эскалаций предложили и сколько он взял, сколько вернул обратно, сколько
тяжёлых клиентов прошло за окно.

Что запрещено и почему: субъективные оценки «как вы себя чувствуете» и всё, что
ломает личное пространство — движения мыши, промежутки между нажатиями,
активность экрана. Это и этически недопустимо, и методологически бесполезно:
такие признаки измеряют присутствие за компьютером, а не способность работать.

Главная идея: сравниваем оператора не с другими, а с ним же. У новичка и у
ветерана разные нормы, и абсолютное время ответа ничего не говорит; а рост
относительно собственной базы — говорит.

Это прокси, а не измерение выгорания. Его валидность неизвестна, пока не
сверена с внешним исходом (текучесть, больничные). Поэтому число годится для
балансировки нагрузки и не годится для наказаний.
"""
from statistics import median

SHORT_WINDOW = 2 * 3600          # два часа — где ищем отклонение
BASE_WINDOW = 14 * 24 * 3600     # две недели — его собственная норма
MIN_SAMPLES = 3                  # меньше трёх точек — медиана не медиана
HEAVY_TONE = 0.7
MAX_DRIFT = 3.0                  # страховка от одной аномальной недели

# Веса слагаемых. Сумма 1.0, чтобы нагрузка была в диапазоне 0..1.
W_DRIFT = 0.4
W_HEAVY = 0.25
W_TAKE = 0.15
W_QUALITY = 0.2


def _values(events, now: float, window: float) -> list[float]:
    return [value for moment, value in events if 0 <= now - moment <= window]


def drift(responses, now: float) -> float:
    """Во сколько раз он медленнее себя обычного. 1.0 — как всегда."""
    short = _values(responses, now, SHORT_WINDOW)
    base = _values(responses, now, BASE_WINDOW)
    if len(short) < MIN_SAMPLES or len(base) < MIN_SAMPLES:
        return 1.0

    normal = median(base)
    if normal <= 0:
        return 1.0
    return min(MAX_DRIFT, median(short) / normal)


def heavy_share(heavy, responses, now: float) -> float:
    """Доля тяжёлых клиентов за окно: сколько злых из сколько было."""
    recent = _values(responses, now, SHORT_WINDOW)
    if not recent:
        return 0.0

    # Тяжёлые приходят как моменты времени, без значения.
    hard = [moment for moment in heavy if 0 <= now - moment <= SHORT_WINDOW]
    return min(1.0, len(hard) / len(recent))


def take_rate(offered: int, claimed: int) -> float:
    """Какую долю предложенных задач он берёт. 1.0 — берёт всё."""
    return claimed / offered if offered else 1.0


def quality(ratings, now: float) -> float:
    """Средняя оценка клиентов за базу, приведённая к 0..1. Нет оценок — 1.0."""
    scores = _values(ratings, now, BASE_WINDOW)
    if not scores:
        return 1.0
    return max(0.0, min(1.0, median(scores) / 5.0))


def load_index(*, drift_ratio: float, heavy: float, taken: float, rated: float) -> float:
    """Нагрузка 0..1 из четырёх наблюдаемых слагаемых."""
    value = (
        W_DRIFT * max(0.0, drift_ratio - 1.0) / (MAX_DRIFT - 1.0)
        + W_HEAVY * heavy
        + W_TAKE * (1.0 - taken)
        + W_QUALITY * (1.0 - rated)
    )
    return max(0.0, min(1.0, value))


def capacity(
    *,
    responses,
    heavy,
    ratings,
    offered: int,
    claimed: int,
    now: float,
) -> float:
    """Запас сил 0..1. 1.0 — как обычно, 0.0 — на пределе."""
    load = load_index(
        drift_ratio=drift(responses, now),
        heavy=heavy_share(heavy, responses, now),
        taken=take_rate(offered, claimed),
        rated=quality(ratings, now),
    )
    return round(1.0 - load, 3)


def explain(*, responses, heavy, ratings, offered: int, claimed: int, now: float) -> dict:
    """Почему такой запас: для оператора и для разбора."""
    drift_ratio = drift(responses, now)
    heavy_value = heavy_share(heavy, responses, now)
    taken = take_rate(offered, claimed)
    rated = quality(ratings, now)

    return {
        "drift": round(drift_ratio, 2),
        "heavy_share": round(heavy_value, 2),
        "take_rate": round(taken, 2),
        "quality": round(rated, 2),
        "capacity": capacity(
            responses=responses,
            heavy=heavy,
            ratings=ratings,
            offered=offered,
            claimed=claimed,
            now=now,
        ),
    }
