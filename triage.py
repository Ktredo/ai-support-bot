# triage.py
"""Проверка, что поисковый запрос не потерял суть вопроса.

Триаж переписывает вопрос клиента в короткий запрос для поиска. Иногда
переформулировка меняет смысл: «Вы не имеете права списывать всю зарплату» →
«как отметить списание зарплаты с карты». Поиск уезжает не туда, и бот
отвечает не на тот вопрос.

Проверка детерминированная: сравниваем значимые слова вопроса и запроса.
Если запрос сохранил слишком мало — ищем по исходному вопросу.
"""
import re

# Служебные слова: не несут фактов и не должны влиять на оценку.
STOPWORDS = frozenset("""
а без бы был была были было быть в вам вас ваш весь во вот все всего всех вы
где да даже для до его ее если есть еще же за здесь и из или им их к как какая
какие какой когда ко кто ли либо мне меня может мной мы на надо наш не него нее
нет ни них но ну о об однако он она они оно от очень по под при про с со так
также такой там те тем то того тоже той только том ты у уже хотя чего чей чем
что чтобы чье чья эта эти это я всю всё свой своя свои себя тебя тебе
""".split())

# Грубый стемминг: сравниваем первые символы, чтобы «списывать» и «списание»
# считались одним словом. Полноценный стеммер здесь не нужен и не оправдан.
PREFIX = 4

# Какую долю значимых слов вопроса запрос обязан сохранить.
MIN_RETENTION = 0.6

# В этих режимах переформулировка по эмоции — задуманное поведение
# («хочу пиццу чтобы побеждать в доте» → «сытная пицца для геймера»),
# поэтому проверка к ним не применяется.
UNVALIDATED_MODES = frozenset({"pizza_guest", "pizza_delivery"})


def content_words(text: str) -> set[str]:
    """Значимые слова: без служебных и односимвольных."""
    words = re.findall(r"\w+", (text or "").lower())
    return {word for word in words if len(word) > 1 and word not in STOPWORDS}


def retention(question: str, query: str) -> float:
    """Доля значимых слов вопроса, сохранившихся в запросе (0..1)."""
    question_words = content_words(question)
    if not question_words:
        # В вопросе нет фактов (одни служебные слова) — оценивать нечего.
        return 1.0

    query_stems = {word[:PREFIX] for word in content_words(query)}
    kept = sum(1 for word in question_words if word[:PREFIX] in query_stems)
    return kept / len(question_words)


def check_rewrite(
    question: str,
    query: str,
    mode: str | None = None,
    min_retention: float = MIN_RETENTION,
) -> tuple[bool, float]:
    """Можно ли доверять переформулировке.

    Возвращает (доверяем, доля сохранённых слов).
    """
    score = retention(question, query)

    if mode in UNVALIDATED_MODES:
        return True, score
    if not (query or "").strip():
        return False, score
    return score >= min_retention, score
