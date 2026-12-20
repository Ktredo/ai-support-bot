# triage.py
"""Проверка, что поисковый запрос не потерял суть вопроса.

Триаж переписывает вопрос клиента в короткий запрос для поиска. Иногда
переформулировка меняет смысл: «Вы не имеете права списывать всю зарплату» →
«как отметить списание зарплаты с карты». Поиск уезжает не туда, и бот
отвечает не на тот вопрос.

Проверка детерминированная: сравниваем значимые слова вопроса и запроса.
Если запрос сохранил слишком мало — ищем по исходному вопросу.

Слова взвешены по редкости (IDF): потеря редкого слова «списали» опаснее, чем
потеря частого «почему». Без весов модель может заменить главный глагол на
противоположный, сохранив длину фразы, и проверка этого не заметит.
"""
import math
import re
from collections import Counter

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


def stems(text: str) -> set[str]:
    """Значимые слова в виде основ."""
    return {word[:PREFIX] for word in content_words(text)}


def build_idf(documents, floor: float = 1.0) -> dict[str, float]:
    """Веса слов по редкости: чем реже основа встречается, тем она важнее.

    Считается по корпусу (у нас — вопросы базы знаний). Пустой корпус даёт
    пустой словарь, и тогда работает обычный, невзвешенный подсчёт.
    """
    documents = list(documents)
    if not documents:
        return {}

    frequency: Counter = Counter()
    for document in documents:
        for stem in stems(document):
            frequency[stem] += 1

    total = len(documents)
    return {
        stem: math.log((total + 1) / (count + 1)) + floor
        for stem, count in frequency.items()
    }


def retention(question: str, query: str, idf: dict[str, float] | None = None) -> float:
    """Доля значимых слов вопроса, сохранившихся в запросе (0..1).

    С idf каждое слово входит со своим весом: потеря редкого слова снижает
    оценку сильнее, чем потеря частого.
    """
    question_stems = stems(question)
    if not question_stems:
        # В вопросе нет фактов (одни служебные слова) — оценивать нечего.
        return 1.0

    query_stems = stems(query)

    if not idf:
        return len(question_stems & query_stems) / len(question_stems)

    default_weight = max(idf.values())
    total = sum(idf.get(stem, default_weight) for stem in question_stems)
    kept = sum(
        idf.get(stem, default_weight)
        for stem in (question_stems & query_stems)
    )
    return kept / total if total else 1.0


def word_swap(question: str, query: str) -> str:
    """Ищет подмену: слова вопроса потеряны, а вместо них появились новые.

    Сжатие только выбрасывает слова — это нормально. Если же запрос что-то
    выбросил и что-то добавил, он не сжимает, а заменяет. Именно так выглядит
    «Почему списали зарплату» → «Почему я получила зарплату»: длина та же,
    смысл противоположный.

    Правило намеренно строгое: часть полезных переформулировок оно тоже
    отклонит. Откат к исходному вопросу безопаснее неверного поиска.

    Возвращает описание проблемы или пустую строку.
    """
    question_stems = stems(question)
    query_stems = stems(query)

    lost = question_stems - query_stems
    added = query_stems - question_stems

    if lost and added:
        return (
            f"потеряно: {', '.join(sorted(lost))}; "
            f"добавлено: {', '.join(sorted(added))}"
        )
    return ""


# Отрицания в вопросе и запросе должны совпадать по числу: «почему списали» и
# «почему НЕ списали» — разные вопросы, хотя значимые слова одни и те же.
NEGATION_WORDS = frozenset({"не", "нет", "нельзя", "ни", "без"})


def negation_count(text: str) -> int:
    words = re.findall(r"\w+", (text or "").lower())
    return sum(1 for word in words if word in NEGATION_WORDS)


def check_rewrite(
    question: str,
    query: str,
    mode: str | None = None,
    min_retention: float = MIN_RETENTION,
    idf: dict[str, float] | None = None,
) -> tuple[bool, float]:
    """Можно ли доверять переформулировке.

    Возвращает (доверяем, доля сохранённых слов).
    """
    score = retention(question, query, idf)

    if mode in UNVALIDATED_MODES:
        return True, score
    if not (query or "").strip():
        return False, score
    if negation_count(question) != negation_count(query):
        return False, score
    if score < min_retention:
        return False, score
    if word_swap(question, query):
        return False, score
    return True, score
