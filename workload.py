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

Что проверено, а что нет. Проверка на публичном датасете (86 тысяч тикетов с
агентами, временем ответа и CSAT) дала корреляцию дрейфа с оценкой **0.00**:
у «замедлившихся» и у «в норме» средний CSAT одинаковый. Датасет оказался
синтетическим — поле оценки агента константа во всех строках, — поэтому сигнала
в нём нет и вывод о жизни сделать нельзя. Итог: **вес дрейфа не валидирован**,
это объявленная гипотеза. CSAT измеряется напрямую, поэтому его вес законен.
"""
import os
from dataclasses import dataclass
from statistics import median

SHORT_WINDOW = 2 * 3600          # два часа — где ищем отклонение
BASE_WINDOW = 14 * 24 * 3600     # две недели — его собственная норма
MIN_SAMPLES = 3                  # меньше трёх точек — медиана не медиана
HEAVY_TONE = 0.7
MAX_DRIFT = 3.0                  # страховка от одной аномальной недели


@dataclass(frozen=True)
class Weights:
    """Веса слагаемых нагрузки. Выносятся в конфиг, потому что часть из них
    не проверена на реальных данных."""

    drift: float = 0.4
    heavy: float = 0.25
    take: float = 0.15
    quality: float = 0.2

    def total(self) -> float:
        return self.drift + self.heavy + self.take + self.quality


DEFAULT_WEIGHTS = Weights()

# Эти слагаемые не проверены на данных, где есть сигнал. Пока это гипотезы.
UNVALIDATED = ("drift", "take")


def weights_from_env(env=None) -> Weights:
    """Веса из окружения: WORKLOAD_W_DRIFT, _HEAVY, _TAKE, _QUALITY."""
    source = os.environ if env is None else env

    def read(name: str, fallback: float) -> float:
        try:
            value = float(source.get(name, fallback))
        except (TypeError, ValueError):
            return fallback
        return max(0.0, value)

    return Weights(
        drift=read("WORKLOAD_W_DRIFT", DEFAULT_WEIGHTS.drift),
        heavy=read("WORKLOAD_W_HEAVY", DEFAULT_WEIGHTS.heavy),
        take=read("WORKLOAD_W_TAKE", DEFAULT_WEIGHTS.take),
        quality=read("WORKLOAD_W_QUALITY", DEFAULT_WEIGHTS.quality),
    )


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


def load_index(
    *,
    drift_ratio: float,
    heavy: float,
    taken: float,
    rated: float,
    weights: Weights | None = None,
) -> float:
    """Нагрузка 0..1 из четырёх наблюдаемых слагаемых."""
    weights = weights or DEFAULT_WEIGHTS
    total = weights.total() or 1.0

    value = (
        weights.drift * max(0.0, drift_ratio - 1.0) / (MAX_DRIFT - 1.0)
        + weights.heavy * heavy
        + weights.take * (1.0 - taken)
        + weights.quality * (1.0 - rated)
    )
    return max(0.0, min(1.0, value / total))


def capacity(
    *,
    responses,
    heavy,
    ratings,
    offered: int,
    claimed: int,
    now: float,
    weights: Weights | None = None,
) -> float:
    """Запас сил 0..1. 1.0 — как обычно, 0.0 — на пределе."""
    load = load_index(
        drift_ratio=drift(responses, now),
        heavy=heavy_share(heavy, responses, now),
        taken=take_rate(offered, claimed),
        rated=quality(ratings, now),
        weights=weights,
    )
    return round(1.0 - load, 3)


def explain(
    *, responses, heavy, ratings, offered: int, claimed: int, now: float, weights: Weights | None = None
) -> dict:
    """Почему такой запас: для оператора и для разбора."""
    weights = weights or DEFAULT_WEIGHTS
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
            weights=weights,
        ),
        "weights": {
            "drift": weights.drift,
            "heavy": weights.heavy,
            "take": weights.take,
            "quality": weights.quality,
        },
        "unvalidated": list(UNVALIDATED),
    }
