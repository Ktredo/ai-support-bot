# kb.py
"""Разбор базы знаний: разделы по доменам и нарезка на чанки.

Вынесено из qdrant_rag, чтобы правила нарезки и разметки проверялись тестами
без Qdrant и без эмбеддингов.
"""
import os
import re

COMMON_DOMAIN = "common"

# Соответствие режимов и доменов базы знаний. Пиццерийные режимы делят один
# домен: меню и правила доставки нужны всем троим.
MODE_DOMAINS = {
    "bank_support": "bank",
    "pizza_guest": "pizza",
    "pizza_delivery": "pizza",
    "pizza_staff": "pizza",
}

# Раздел объявляется строкой вида "# [bank]". Пока разделов нет, весь файл
# попадает в common и фильтрация по режиму просто не применяется.
SECTION_RE = re.compile(r"^\s*#{1,3}\s*\[(?P<domain>[a-zA-Z0-9_]+)\]\s*$")

MIN_CHUNK_LEN = 50
MAX_BLOCK_LEN = 1000
MAX_CHUNK_LEN = 800

# Какая база грузится. Боевая база в репозиторий не попадает: в публичной
# версии лежит демонстрационная, а свою можно подсунуть переменной окружения.
KB_ENV = "KB_PATH"
DEFAULT_KB = "knowledge_base.txt"
DEMO_KB = "knowledge_base_demo.txt"


def resolve_path(default: str = DEFAULT_KB, demo: str = DEMO_KB) -> str:
    """Путь к базе: переменная окружения, затем локальная, затем демо."""
    from_env = os.getenv(KB_ENV)
    if from_env:
        return from_env
    if os.path.exists(default):
        return default
    return demo


def domain_for_mode(mode: str | None) -> str | None:
    """Домен, по которому фильтровать поиск для этого режима."""
    if not mode:
        return None
    return MODE_DOMAINS.get(mode)


def split_sections(text: str) -> list[tuple[str, str]]:
    """Делит текст на разделы по маркерам. Возвращает [(домен, текст)]."""
    sections: list[tuple[str, list[str]]] = []
    current_domain = COMMON_DOMAIN
    current_lines: list[str] = []

    for line in text.splitlines():
        match = SECTION_RE.match(line)
        if match:
            sections.append((current_domain, current_lines))
            current_domain = match.group("domain").lower()
            current_lines = []
            continue
        current_lines.append(line)

    sections.append((current_domain, current_lines))

    result = []
    for domain, lines in sections:
        body = "\n".join(lines)
        if body.strip():
            result.append((domain, body))
    return result


def split_blocks(text: str) -> list[str]:
    """Режет раздел на чанки: по пустым строкам, длинные блоки — по предложениям."""
    chunks: list[str] = []

    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block or len(block) < MIN_CHUNK_LEN:
            continue

        if len(block) <= MAX_BLOCK_LEN:
            chunks.append(block)
            continue

        current = ""
        for sentence in re.split(r"(?<=[.!?]) +", block):
            if len(current) + len(sentence) < MAX_CHUNK_LEN:
                current += sentence + " "
            else:
                if len(current.strip()) > MIN_CHUNK_LEN:
                    chunks.append(current.strip())
                current = sentence + " "
        if len(current.strip()) > MIN_CHUNK_LEN:
            chunks.append(current.strip())

    return chunks


def load_chunks(path: str) -> list[tuple[str, str]]:
    """Читает файл базы знаний и возвращает [(домен, чанк)]."""
    if not os.path.exists(path):
        return []

    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read()

    items: list[tuple[str, str]] = []
    for domain, section in split_sections(text):
        for chunk in split_blocks(section):
            items.append((domain, chunk))
    return items


def parse_qa(chunk: str) -> tuple[str, str] | None:
    """Достает пару (вопрос, ответ) из чанка формата «ВОПРОС: … / ОТВЕТ: …»."""
    if "ВОПРОС:" not in chunk or "ОТВЕТ:" not in chunk:
        return None

    head, _, tail = chunk.partition("ОТВЕТ:")
    question = head.split("ВОПРОС:", 1)[1].strip()
    answer = tail.strip()
    if not question or not answer:
        return None
    return question, answer


def parse_coverage(items) -> tuple[int, int]:
    """Сколько кусков разобрано как «ВОПРОС/ОТВЕТ», сколько нет.

    Смена формата базы не роняет бота: кусок просто выпадает из быстрого пути.
    Поэтому потерю надо считать и показывать, а не обнаруживать постфактум.
    """
    parsed = sum(1 for _, text in items if parse_qa(text))
    return parsed, len(items) - parsed
