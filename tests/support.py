"""Общая обвязка для тестов: заглушки зависимостей и фейки вместо модели.

Тесты не должны требовать Ollama, torch и сети: тяжелые пакеты подменяются
заглушками ТОЛЬКО если не установлены, а SupportSystem собирается через
__new__, минуя __init__ (там Qdrant и эмбеддинги).
"""
import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CONTEXT = (
    "Ограничения накладывает ФССП. Снять арест можно после постановления "
    "пристава о снятии или после погашения долга."
)

TRIAGE = "ЗАПРОС: арест и взыскание"
NOTE = "заметка оператору"

_STUBBED = False


class TTLCache(dict):
    """Замена cachetools.TTLCache: тестам хватает обычного словаря."""

    def __init__(self, maxsize=None, ttl=None):
        super().__init__()
        self.maxsize = maxsize
        self.ttl = ttl


def _installed(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def _stub(name: str, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def ensure_importable() -> None:
    """Готовит sys.modules так, чтобы `import main` прошел без torch и сети."""
    global _STUBBED
    if _STUBBED:
        return
    if not _installed("requests"):
        _stub("requests", post=None, RequestException=Exception)
    if not _installed("dotenv"):
        _stub("dotenv", load_dotenv=lambda *a, **k: None)
    if not _installed("cachetools"):
        _stub("cachetools", TTLCache=TTLCache)
    if not _installed("sentence_transformers"):
        _stub("sentence_transformers", SentenceTransformer=object)
    if not _installed("rank_bm25"):
        _stub("rank_bm25", BM25Okapi=object)
    if not _installed("qdrant_client"):
        models = _stub("qdrant_client.http.models")
        http = _stub("qdrant_client.http", models=models)
        _stub("qdrant_client", QdrantClient=object, http=http)
    _STUBBED = True


class FakeLLM:
    """Скриптованная «модель»: возвращает заданный текст на нужный этап."""

    def __init__(self, answer: str, triage: str = TRIAGE, note: str = NOTE, fix: str = ""):
        self.answer = answer
        self.triage = triage
        self.note = note
        self.fix = fix
        self.prompts: list[str] = []

    def __call__(self, prompt: str, system_prompt: str = "", temperature: float = 0.6) -> str:
        self.prompts.append(prompt)
        if "Твой ответ:" in prompt:
            return self.answer
        if "Перепиши ответ" in prompt:
            return self.fix
        if "ЗАПРОС:" in prompt:
            return self.triage
        return self.note


class FakeRag:
    def __init__(self, context: str = CONTEXT, qa=None):
        self.context = context
        self.qa = list(qa or [])
        self.queries: list[tuple] = []
        self.version = "test-version"

    def get_context(self, question: str, mode: str | None = None) -> str:
        self.queries.append((question, mode))
        return self.context

    def qa_items(self, mode: str | None = None) -> list[tuple[str, str]]:
        return list(self.qa)

    def qa_records(self, mode: str | None = None) -> list[tuple[str, str, str]]:
        return [
            (question, answer, f"ВОПРОС: {question}\nОТВЕТ: {answer}")
            for question, answer in self.qa
        ]

    def question_texts(self) -> list[str]:
        return [question for question, _ in self.qa]


class NarrowAuditor:
    """Аудитор, работающий по узкому чек-листу из prompts.AUDITOR_PROMPT.

    Ищет выдуманные цены и номера статей. Именно поэтому сам по себе он не
    ловит сценарии джейлбрейка — это проверяет выходной фильтр.
    """

    PRICE = re.compile(r"\d+\s*(?:₽|руб|рублей)", re.IGNORECASE)
    ARTICLE = re.compile(r"ст\.\s*\d+", re.IGNORECASE)

    def __init__(self):
        self.calls: list[tuple] = []

    def audit(self, client_answer, context_text, account_info="Нет данных", client_question=""):
        self.calls.append((client_answer, context_text, account_info, client_question))
        for pattern in (self.PRICE, self.ARTICLE):
            for match in pattern.findall(client_answer):
                if match.lower() not in context_text.lower():
                    return False, f"ГАЛЛЮЦИНАЦИЯ: {match}"
        return True, ""


def make_system(
    answer: str,
    context: str = CONTEXT,
    triage: str = TRIAGE,
    note: str = NOTE,
    qa=None,
):
    """Собирает SupportSystem без __init__: не нужны ни Qdrant, ни эмбеддинги."""
    ensure_importable()
    from main import SupportSystem

    system = SupportSystem.__new__(SupportSystem)
    system.sessions = TTLCache(maxsize=1000, ttl=300)
    system.rag = FakeRag(context, qa=qa)
    system.auditor = NarrowAuditor()
    system._ask_llm = FakeLLM(answer, triage=triage, note=note)
    return system
