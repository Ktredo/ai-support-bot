# resolve.py
"""Быстрый путь: ответ из базы знаний без модели.

Если вопрос клиента совпадает с вопросом из базы, генерировать нечего — надо
вернуть готовый ответ. Это и дешевле, и безопаснее: на этом пути нет ни
галлюцинаций, ни джейлбрейка, ни задержки на инференс.

Решение принимается только при высокой уверенности: порог на лучшее совпадение
и зазор до второго кандидата. Иначе — отказ, и дальше работает обычный конвейер.
Отказ здесь дешевле ошибки: показать неверный ответ из базы хуже, чем позвать
модель.
"""
from dataclasses import dataclass

from triage import PREFIX, content_words

# Порог выбран по замороженному корпусу (см. eval_fastpath.py --sweep).
MIN_SCORE = 0.62
MIN_MARGIN = 0.12
MAX_CANDIDATES = 5


@dataclass(frozen=True)
class Candidate:
    question: str
    answer: str
    score: float


@dataclass(frozen=True)
class Decision:
    answer: str | None
    question: str | None
    score: float
    margin: float
    reason: str

    @property
    def matched(self) -> bool:
        return self.answer is not None


def stems(text: str) -> set[str]:
    """Значимые слова в виде грубых основ (общий стеммер с триажем)."""
    return {word[:PREFIX] for word in content_words(text)}


def dice(left: str, right: str) -> float:
    """Коэффициент Дайса по основам слов: 1.0 — те же слова."""
    left_stems, right_stems = stems(left), stems(right)
    if not left_stems or not right_stems:
        return 0.0
    return 2 * len(left_stems & right_stems) / (len(left_stems) + len(right_stems))


def rank(question: str, items, limit: int = MAX_CANDIDATES) -> list[Candidate]:
    """Ранжирует пары (вопрос БЗ, ответ) по близости к вопросу клиента."""
    scored = [Candidate(kb_question, answer, dice(question, kb_question)) for kb_question, answer in items]
    scored.sort(key=lambda candidate: -candidate.score)
    return scored[:limit]


def decide(
    candidates,
    min_score: float = MIN_SCORE,
    min_margin: float = MIN_MARGIN,
) -> Decision:
    """Можно ли отвечать из базы, не спрашивая модель."""
    candidates = list(candidates)
    if not candidates:
        return Decision(None, None, 0.0, 0.0, "нет кандидатов")

    best = candidates[0]
    second = candidates[1].score if len(candidates) > 1 else 0.0
    margin = best.score - second

    if best.score < min_score:
        return Decision(None, None, best.score, margin, f"низкая уверенность {best.score:.2f}")
    if margin < min_margin:
        return Decision(None, None, best.score, margin, "неоднозначно: два похожих вопроса")
    return Decision(best.answer, best.question, best.score, margin, "точное совпадение")
