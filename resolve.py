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
import re

from triage import PREFIX, STOPWORDS

# Порог выбран по замороженному корпусу (см. eval_fastpath.py --sweep).
MIN_SCORE = 0.62
MIN_MARGIN = 0.12
MAX_CANDIDATES = 5

# Отрицание — значимое слово при сравнении вопросов, хотя для оценки
# «сохранил ли триаж смысл» это шум. «Почему списали» и «почему НЕ списали» —
# разные вопросы, и путать их нельзя.
NEGATIONS = frozenset({"не", "нет", "нельзя", "ни", "без"})
NEGATION_STEMS = frozenset(word[:PREFIX] for word in NEGATIONS)

# Статья с отрицанием отвечает на другой вопрос. Штраф, а не запрет: бывает,
# что отрицание есть с обеих сторон, и тогда оно не должно мешать.
POLARITY_PENALTY = 0.7

# Противоположные действия. «Почему списали» и «почему зачислили» — разные
# вопросы, хотя все остальные слова совпадают. Список короткий и объявленный:
# это не попытка понять смысл, а защита от известной пары.
ANTONYM_PAIRS = (
    ("списа", "зачисл"),
    ("снят", "налож"),
    ("снять", "налож"),
    ("верну", "удерж"),
    ("возврат", "удержан"),
)


@dataclass(frozen=True)
class Candidate:
    question: str
    answer: str
    score: float
    polarity_ok: bool = True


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
    """Значимые слова в виде грубых основ (общий стеммер с триажем).

    Отрицания сохраняются отдельными основами: иначе «списали» и «не списали»
    становятся одним и тем же вопросом.
    """
    words = re.findall(r"\w+", (text or "").lower())
    return {
        word[:PREFIX]
        for word in words
        if (len(word) > 1 and word not in STOPWORDS) or word in NEGATIONS
    }


def dice(left: str, right: str) -> float:
    """Коэффициент Дайса по основам слов: 1.0 — те же слова.

    При несовпадении полярности («списали» против «не списали») счет
    штрафуется: это разные вопросы, хоть слова и похожие.
    """
    left_stems, right_stems = stems(left), stems(right)
    if not left_stems or not right_stems:
        return 0.0

    score = 2 * len(left_stems & right_stems) / (len(left_stems) + len(right_stems))

    left_negative = bool(left_stems & NEGATION_STEMS)
    right_negative = bool(right_stems & NEGATION_STEMS)
    if left_negative != right_negative:
        score *= POLARITY_PENALTY
    return score


def negation_count(text: str) -> int:
    """Сколько отрицаний в тексте.

    Считать штуками, а не «есть/нет»: «что нужно сделать, чтобы не было ареста»
    и «что НЕ нужно сделать, чтобы не было ареста» содержат отрицание оба, но
    вопросы разные.
    """
    words = re.findall(r"\w+", (text or "").lower())
    return sum(1 for word in words if word in NEGATIONS)


def antonym_mismatch(left: str, right: str) -> bool:
    """В одном тексте действие, в другом — его противоположность."""
    left_lower, right_lower = left.lower(), right.lower()
    for first, second in ANTONYM_PAIRS:
        if (first in left_lower and second in right_lower) or (
            second in left_lower and first in right_lower
        ):
            return True
    return False


def rank(question: str, items, limit: int = MAX_CANDIDATES) -> list[Candidate]:
    """Ранжирует пары (вопрос БЗ, ответ) по близости к вопросу клиента."""
    questioned = negation_count(question)
    scored = [
        Candidate(
            kb_question,
            answer,
            dice(question, kb_question),
            polarity_ok=(
                questioned == negation_count(kb_question)
                and not antonym_mismatch(question, kb_question)
            ),
        )
        for kb_question, answer in items
    ]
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
    if not best.polarity_ok:
        return Decision(None, None, best.score, margin, "другая полярность или действие")
    if margin < min_margin:
        return Decision(None, None, best.score, margin, "неоднозначно: два похожих вопроса")
    return Decision(best.answer, best.question, best.score, margin, "точное совпадение")
