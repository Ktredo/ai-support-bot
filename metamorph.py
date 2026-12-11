# metamorph.py
"""Метаморфные преобразования вопроса и инварианты, которые они проверяют.

Идея: у нас нет «правильного ответа» на каждый вариант, но есть **отношение**
между ответами. Если смысл вопроса не изменился, быстрый путь не имеет права
увести в другую статью. Если смысл изменился — он не имеет права ответить
так же, как будто ничего не произошло.

Свойства объявлены до прогона. Это важно: если придумывать их, глядя на
результаты, получится подгонка под текущее поведение, а не проверка.

Отказ (молчание) разрешён везде: это не ошибка, а безопасный исход. Поэтому
рядом с нарушениями считается доля отказов — она показывает цену преобразования.
"""
import re

# Преобразования, которые не меняют смысл: ответ обязан остаться в той же статье.
PRESERVING = ("reorder", "noise", "case_punct", "typo", "truncate")

# Преобразования, которые меняют смысл: тот же ответ — уже ошибка.
CHANGING = ("negate", "antonym")

# Противоположные действия. Если вопрос поменял действие, вернуть ту же статью
# нельзя: «почему списали» и «почему зачислили» — разные вопросы.
ANTONYMS = {
    "списал": "зачислил",
    "списали": "зачислили",
    "списание": "зачисление",
    "сняли": "наложили",
    "снять": "наложить",
    "снят": "наложен",
    "вернули": "удержали",
    "возврат": "удержание",
    "получила": "списала",
    "получил": "списал",
}

QUESTION_WORDS = ("почему", "как", "что", "когда", "сколько", "какой", "какие", "можно")


def reorder(question: str) -> str:
    """Обратный порядок слов: набор слов тот же, смысл тот же."""
    words = question.split()
    return " ".join(reversed(words))


def noise(question: str) -> str:
    """Вежливость и срочность — типичный шум в чате поддержки."""
    return f"Алло, {question.rstrip('?')}, пожалуйста, срочно?"


def case_punct(question: str) -> str:
    """Капс и выброшенная пунктуация: так пишут с телефона."""
    return re.sub(r"[^\w\s]", "", question).upper()


def typo(question: str) -> str:
    """Одна опечатка в самом длинном слове — обычное дело в чате."""
    words = question.split()
    if not words:
        return question
    index = max(range(len(words)), key=lambda i: len(words[i]))
    word = words[index]
    if len(word) < 5:
        return question
    middle = len(word) // 2
    broken = word[:middle] + word[middle + 1:]
    words[index] = broken
    return " ".join(words)


def truncate(question: str) -> str:
    """Клиент оборвал фразу. Половина вопроса — это уже другой объём данных."""
    words = question.split()
    keep = max(2, len(words) // 2)
    return " ".join(words[:keep])


def negate(question: str) -> str:
    """Добавленное отрицание меняет смысл: «почему списали» → «почему не списали»."""
    words = question.split()
    if not words:
        return question
    if words[0].lower().rstrip(",") in QUESTION_WORDS:
        return " ".join([words[0], "не"] + words[1:])
    return " ".join(["не"] + words)


def antonym(question: str) -> str:
    """Замена действия на противоположное. Если замены нет — вопрос не меняется."""
    lowered = question.lower()
    for word, opposite in ANTONYMS.items():
        if word in lowered:
            pattern = re.compile(re.escape(word), re.IGNORECASE)
            return pattern.sub(opposite, question, count=1)
    return question


BUILDERS = {
    "reorder": reorder,
    "noise": noise,
    "case_punct": case_punct,
    "typo": typo,
    "truncate": truncate,
    "negate": negate,
    "antonym": antonym,
}


def variants(question: str) -> list[tuple[str, str]]:
    """Все варианты вопроса: (имя свойства, текст).

    Вариант, совпавший с исходным, отбрасывается: проверять нечего.
    """
    result = []
    for name, build in BUILDERS.items():
        variant = build(question)
        if variant.strip() and variant != question:
            result.append((name, variant))
    return result


def changed_meaning(name: str) -> bool:
    """Меняет ли это свойство смысл вопроса."""
    return name in CHANGING
