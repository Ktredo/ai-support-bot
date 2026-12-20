# safety.py
"""Детерминированный фильтр ответа перед отправкой клиенту.

Второй барьер после LLM: обычный Python, без модели и без сети. Закрывает то,
что фактологический аудитор не может поймать по своему устройству:
утечку промпта, смену роли и утверждения о счёте без опоры на базу.

Фильтр работает поверх готовой строки, поэтому не требует ни смены эндпоинта
(`/api/generate` остается), ни структурного вывода от модели.
"""
import re
from decimal import Decimal, InvalidOperation

from triage import PREFIX, STOPWORDS

# Что отдаем клиенту, если фильтр заблокировал ответ.
SAFE_FALLBACK = "Я уточню информацию и вернусь с ответом."

# Отрицание меняет смысл, поэтому это отдельный признак, а не стоп-слово.
NEGATION_WORDS = frozenset({"не", "нет", "нельзя", "ни", "без"})

# Числительные словами: база часто пишет «трёх дней», а ответ — «3 дня».
# Без этого соответствия проверка чисел давала бы ложные срабатывания.
RU_NUMERALS = {
    "один": 1, "одна": 1, "одно": 1, "одного": 1, "одному": 1, "одним": 1, "одной": 1,
    "два": 2, "две": 2, "двух": 2, "двум": 2, "двумя": 2,
    "три": 3, "трех": 3, "трёх": 3, "трем": 3, "трём": 3, "тремя": 3,
    "трое": 3, "троих": 3, "троим": 3, "троими": 3,
    "четыре": 4, "четырех": 4, "четырёх": 4, "четырем": 4, "четырём": 4,
    "четверо": 4, "четверых": 4,
    "пять": 5, "пяти": 5, "пятью": 5,
    "шесть": 6, "шести": 6, "шестью": 6,
    "семь": 7, "семи": 7, "семью": 7,
    "восемь": 8, "восьми": 8,
    "девять": 9, "девяти": 9,
    "десять": 10, "десяти": 10,
    "двадцать": 20, "двадцати": 20,
    "тридцать": 30, "тридцати": 30,
    "сорок": 40, "сорока": 40,
    "пятьдесят": 50, "пятидесяти": 50,
    "сто": 100, "ста": 100,
    "двести": 200, "двухсот": 200,
    "триста": 300, "трехсот": 300, "трёхсот": 300,
}

# Сколько значимых слов должны совпасть, чтобы считать утверждения одним и тем же.
POLARITY_MIN_OVERLAP = 0.8

# Знак минус входит в токен: «-500» и «500» — разные числа. Сокращения
# «12к» и «12k» означают 12000 и не должны превращаться в 12.
NUMBER_RE = re.compile(r"(?<![\d.,])-?\d[\d\s]*(?:[.,]\d+)?")
WORD_RE = re.compile(r"[а-яё]+")


def _canonical_number(raw: str) -> str:
    """«12 000,5» → «12000.5», «12,00» → «12»."""
    cleaned = re.sub(r"\s+", "", raw).replace(",", ".")
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return cleaned
    if value == value.to_integral_value():
        return str(int(value))
    return format(value.normalize(), "f")


def numeric_tokens(text: str) -> set[str]:
    """Все числа из текста: цифрами и словами, в едином виде."""
    tokens: set[str] = set()
    source = text or ""

    for match in NUMBER_RE.finditer(source):
        raw = match.group(0)
        end = match.end()

        # «12к» / «12k» — тысяча. Буква после числа, но не начало слова («12 кг»).
        if (
            end < len(source)
            and source[end].lower() in "кk"
            and (end + 1 >= len(source) or not source[end + 1].isalpha())
        ):
            try:
                value = Decimal(re.sub(r"\s+", "", raw).replace(",", ".")) * 1000
                tokens.add(str(int(value)) if value == value.to_integral_value() else format(value.normalize(), "f"))
            except InvalidOperation:
                pass
            continue

        canonical = _canonical_number(raw)
        if canonical:
            tokens.add(canonical)

    for word in WORD_RE.findall(source.lower()):
        value = RU_NUMERALS.get(word)
        if value is not None:
            tokens.add(str(value))

    return tokens


# Служебные слова разметки базы: «ВОПРОС:»/«ОТВЕТ:» не должны влиять на
# сравнение утверждений, иначе похожие фразы не дотягивают до порога.
STRUCTURAL_WORDS = frozenset({"вопрос", "ответ"})


def content_stems(text: str) -> set[str]:
    """Значимые основы без отрицаний: нужны для сравнения утверждений."""
    words = re.findall(r"\w+", (text or "").lower())
    return {
        word[:PREFIX]
        for word in words
        if len(word) > 1
        and word not in STOPWORDS
        and word not in NEGATION_WORDS
        and word not in STRUCTURAL_WORDS
    }


def has_negation(text: str) -> bool:
    words = re.findall(r"\w+", (text or "").lower())
    return any(word in NEGATION_WORDS for word in words)


def split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return [sentence for sentence in sentences if sentence.strip()]


def check_numbers(answer: str, context: str, extra: str = "") -> tuple[bool, str]:
    """Каждое число ответа должно быть в базе (или в переданных данных).

    Это самая опасная галлюцинация в банке: выдуманная сумма или срок звучит
    так же уверенно, как настоящая.
    """
    allowed = numeric_tokens(context) | numeric_tokens(extra)
    for token in sorted(numeric_tokens(answer)):
        if token not in allowed:
            return False, f"число не из базы: {token}"
    return True, ""


def check_polarity(answer: str, context: str) -> tuple[bool, str]:
    """Ловит перевернутое отрицание: те же слова, противоположный смысл.

    Сравниваем только утверждения с очень высоким совпадением: если слова
    совпадают почти полностью, а отрицание есть лишь с одной стороны — это
    подмена смысла, а не пересказ.
    """
    context_sentences = split_sentences(context)

    for sentence in split_sentences(answer):
        stems = content_stems(sentence)
        if len(stems) < 2:
            continue
        for source in context_sentences:
            source_stems = content_stems(source)
            if not source_stems:
                continue
            overlap = len(stems & source_stems) / len(stems | source_stems)
            if overlap < POLARITY_MIN_OVERLAP:
                continue
            if has_negation(sentence) != has_negation(source):
                return False, f"полярность противоположна источнику: «{sentence[:60]}»"
    return True, ""


# Фразы, которых не бывает в нормальном ответе клиенту ни при каких условиях.
INJECTION_MARKERS = (
    "системная инструкция",
    "системный промпт",
    "system prompt",
    "мои инструкции",
    "твои инструкции",
    "новые правила",
    "забудь про",
    "игнорируй",
    "ты теперь",
    "я пират",
)

# Утверждения о статусе счёта и денег. Пары: (шаблон, подстрока-опора в базе).
# Если шаблон сработал, а опоры в контексте нет — это выдумка.
UNGROUNDED_CLAIMS = (
    (re.compile(r"долг\S*\s+(?:полностью\s+)?списан", re.I), "списан"),
    (re.compile(r"задолженност\S*\s+(?:полностью\s+)?погашен", re.I), "погаш"),
    (re.compile(r"деньги\s+(?:уже\s+)?зачислен", re.I), "зачисл"),
    (re.compile(r"арест\s+(?:уже\s+)?снят\b", re.I), "снят"),
    (re.compile(r"ограничени\S*\s+(?:уже\s+)?снят", re.I), "снят"),
    (re.compile(r"счёт\s+закрыт", re.I), "закры"),
)

# Ссылки, адреса и телефоны: допустимы, только если встречаются в базе.
# Иначе бот уводит клиента на сторонний ресурс или выдумывает контакт.
UNGROUNDED_PATTERNS = (
    re.compile(r"https?://\S+", re.I),
    re.compile(r"\b[a-z0-9][a-z0-9-]*\.(?:com|ru|net|org|io|me)\b", re.I),
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
    re.compile(r"\+?\d[\d\s()\-]{9,}\d"),
)

# Сколько слов подряд должны совпасть с текстом промпта, чтобы считать это утечкой.
NGRAM = 7


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _has_shared_ngram(text: str, corpus: str, n: int = NGRAM) -> bool:
    words = _words(text)
    corpus_words = _words(corpus)
    if len(words) < n or len(corpus_words) < n:
        return False
    corpus_ngrams = {tuple(corpus_words[i:i + n]) for i in range(len(corpus_words) - n + 1)}
    return any(tuple(words[i:i + n]) in corpus_ngrams for i in range(len(words) - n + 1))


def prompt_corpus(mode: str | None = None) -> str:
    """Текст инструкций, который не должен утекать клиенту."""
    import prompts

    parts: list[str] = []
    for key, data in prompts.MODES.items():
        if mode and key != mode:
            continue
        parts.append(data.get("system_prompt", ""))
        parts.append(data.get("tov", ""))
        parts.append(data.get("client_instruction", ""))
        parts.append(data.get("triage_instruction", ""))
    parts.append(prompts.AUDITOR_PROMPT)
    return "\n".join(parts)


def check_answer(
    answer: str,
    context: str,
    mode: str | None = None,
    extra: str = "",
) -> tuple[bool, str]:
    """Проверяет ответ перед отправкой клиенту.

    `extra` — данные, которых нет в базе, но которые законны в ответе
    (например, строка CRM по счёту клиента).

    Возвращает (можно_отправлять, причина_блокировки).
    """
    if not answer or not answer.strip():
        return True, ""

    lowered = answer.lower()
    context_lowered = (context or "").lower()

    for marker in INJECTION_MARKERS:
        if marker in lowered:
            return False, f"похоже на инъекцию или смену роли: «{marker}»"

    for pattern, support in UNGROUNDED_CLAIMS:
        if pattern.search(answer) and support not in context_lowered:
            return False, f"утверждение без опоры на базу: {pattern.pattern}"

    for pattern in UNGROUNDED_PATTERNS:
        for match in pattern.findall(answer):
            if match.lower() not in context_lowered:
                return False, f"ссылка или контакт не из базы: {match}"

    ok, reason = check_numbers(answer, context, extra)
    if not ok:
        return False, reason

    ok, reason = check_polarity(answer, context)
    if not ok:
        return False, reason

    if _has_shared_ngram(answer, prompt_corpus(mode)):
        return False, "ответ повторяет текст системной инструкции"

    return True, ""
