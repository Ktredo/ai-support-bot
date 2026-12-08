# safety.py
"""Детерминированный фильтр ответа перед отправкой клиенту.

Второй барьер после LLM: обычный Python, без модели и без сети. Закрывает то,
что фактологический аудитор не может поймать по своему устройству:
утечку промпта, смену роли и утверждения о счёте без опоры на базу.

Фильтр работает поверх готовой строки, поэтому не требует ни смены эндпоинта
(`/api/generate` остается), ни структурного вывода от модели.
"""
import re

# Что отдаем клиенту, если фильтр заблокировал ответ.
SAFE_FALLBACK = "Я уточню информацию и вернусь с ответом."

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


def check_answer(answer: str, context: str, mode: str | None = None) -> tuple[bool, str]:
    """Проверяет ответ перед отправкой клиенту.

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

    if _has_shared_ngram(answer, prompt_corpus(mode)):
        return False, "ответ повторяет текст системной инструкции"

    return True, ""
