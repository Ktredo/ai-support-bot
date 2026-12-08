# selector.py
"""Правила выбора шаблона: без модели, с правом отказа.

Селектор отвечает на один вопрос: «какой шаблон здесь уместен». Три правила,
каждое может вернуть отказ:

1. Сработал ровно один триггер. Два триггера сразу — непонятно, отказ.
2. Статья базы достаточно близка к вопросу. Слабая близость — отказ.
3. Статья действительно про этот интент (topic_words в тексте статьи).
   Иначе получится «валидный, но не тот» шаблон.

Отказ здесь дешевле ошибки: не выбрали — уходит в обычный конвейер.
"""
from dataclasses import dataclass

import resolve
import templates
from triage import content_words

# Близость к статье. Если у шаблона объявлены topic_words, интент уже
# подтвержден темой статьи — хватает низкого порога. Если нет (объяснение),
# требуем сильной лексической связи, иначе легко взять не ту статью.
MIN_ARTICLE_SCORE_TOPIC = 0.2
MIN_ARTICLE_SCORE_PLAIN = 0.5

# Зазор до второй статьи. Две близкие статьи — верный признак того, что
# «похожая, но не та»: лучше отказаться, чем ответить не на тот вопрос.
MIN_ARTICLE_MARGIN = 0.12

FACT_LIMIT = templates.MAX_LITERAL_LEN

# Чем подтверждается вид документа в вопросе, затем — в тексте статьи.
DOCUMENT_HINTS = (
    ("госуслуг", "выписка с «Госуслуг»"),
    ("постановлен", "постановление пристава о снятии"),
    ("фотограф", "фото всех страниц документа"),
    ("фото", "фото всех страниц документа"),
)

PIZZA_NAMES = ("«Диабло»", "«Маргарита»", "«Деревенская»", "«Четыре сыра»")

ANGER_MARKERS = ("не имеете права", "верните", "безобразие", "жалоб")


@dataclass(frozen=True)
class Selection:
    template_id: str
    slots: dict[str, str]
    context: str
    reason: str


def _stems(text: str) -> set[str]:
    return {word[:4] for word in content_words(text)}


def _matches_trigger(question_stems: set[str], trigger: str) -> bool:
    """Все значимые слова триггера есть в вопросе (порядок не важен)."""
    trigger_stems = _stems(trigger)
    return bool(trigger_stems) and trigger_stems <= question_stems


def _fact(answer: str) -> str:
    """Кусок статьи дословно, обрезанный по границе предложения."""
    text = " ".join(answer.split())
    if len(text) <= FACT_LIMIT:
        return text
    cut = text[:FACT_LIMIT]
    dot = cut.rfind(".")
    return cut[: dot + 1] if dot > 50 else cut


def _empathy(question: str) -> str:
    lowered = question.lower()
    if "!" in question or any(marker in lowered for marker in ANGER_MARKERS):
        return "Я понимаю ваше негодование. "
    return ""


def _pick_document(question: str, answer: str) -> str | None:
    lowered_question = question.lower()
    for hint, value in DOCUMENT_HINTS:
        if hint in lowered_question:
            return value
    lowered_answer = answer.lower()
    for hint, value in DOCUMENT_HINTS:
        if hint in lowered_answer:
            return value
    return None


def _pick_pizza(question: str, answer: str) -> str | None:
    lowered_question = question.lower()
    for name in PIZZA_NAMES:
        if name.strip("«»").lower() in lowered_question:
            return name
    lowered_answer = answer.lower()
    for name in PIZZA_NAMES:
        if name.strip("«»").lower() in lowered_answer:
            return name
    return None


def select(question: str, mode: str | None, records) -> Selection | None:
    """Выбирает шаблон и заполняет слоты. None означает «правила не уверены».

    records — последовательность (вопрос статьи, ответ статьи, текст чанка).
    """
    if not question or not records:
        return None

    question_stems = _stems(question)
    matched = [
        template
        for template in templates.allowed_for(mode)
        if template.triggers
        and any(_matches_trigger(question_stems, trigger) for trigger in template.triggers)
    ]
    if len(matched) != 1:
        return None

    template = matched[0]

    scored = sorted(
        ((resolve.dice(question, kb_question), kb_question, answer, chunk)
         for kb_question, answer, chunk in records),
        key=lambda row: -row[0],
    )
    score, kb_question, answer, chunk = scored[0]
    second = scored[1][0] if len(scored) > 1 else 0.0
    if len(scored) > 1 and score - second < MIN_ARTICLE_MARGIN:
        return None

    required = MIN_ARTICLE_SCORE_TOPIC if template.topic_words else MIN_ARTICLE_SCORE_PLAIN
    if score < required:
        return None

    # Тема статьи — это заголовок плюс текст: у пиццы, например, слово «пицца»
    # есть в вопросе статьи, но может отсутствовать в ответе.
    if template.topic_words:
        haystack = f"{kb_question} {answer}".lower()
        if not any(word in haystack for word in template.topic_words):
            return None

    fact = _fact(answer)
    if not fact:
        return None

    slots: dict[str, str] = {"fact": fact}
    if "empathy" in template.slots:
        slots["empathy"] = _empathy(question)
    if "document" in template.slots:
        document = _pick_document(question, answer)
        if not document:
            return None
        slots["document"] = document
    if "pizza" in template.slots:
        pizza = _pick_pizza(question, answer)
        if not pizza:
            return None
        slots["pizza"] = pizza

    return Selection(
        template_id=template.id,
        slots=slots,
        context=chunk,
        reason=f"интент «{template.intent}», статья «{kb_question}», близость {score:.2f}",
    )
