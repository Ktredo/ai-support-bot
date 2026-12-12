# api.py
import hmac
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, field_validator

import auth
import health
import metrics
import prompts
import ratelimit

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger("API")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")

limiter = ratelimit.RateLimiter(
    rate_per_second=float(os.getenv("RATE_LIMIT_PER_SEC", "2")),
    burst=int(os.getenv("RATE_BURST", "10")),
)

# Глобальная ссылка на систему. Заполняется в lifespan (или подменяется в тестах).
system: Any = None


def load_system() -> Any:
    """Создает SupportSystem.

    Импорт намеренно ленивый: main тянет sentence-transformers/torch,
    и без него модуль api импортируется мгновенно (важно для тестов).
    """
    from main import SupportSystem

    return SupportSystem()


def ollama_alive() -> bool:
    return health.tcp_check(OLLAMA_URL, timeout=0.3)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Загружаем модели и базу знаний ОДИН РАЗ при старте сервера."""
    global system
    logger.info("Инициализация SupportSystem...")
    system = load_system()
    logger.info("Система готова к приему запросов!")
    try:
        yield
    finally:
        system = None


app = FastAPI(
    title="AI Support Bot API",
    description="API для умного ассистента поддержки (RAG + Self-Correction)",
    version="1.0.0",
    lifespan=lifespan,
)


# --- Доступ ---
def require_token(authorization: str | None = Header(default=None)) -> str:
    """Проверяет токен, если он задан в API_TOKEN."""
    ok, reason = auth.check_token(authorization, os.getenv("API_TOKEN", ""))
    metrics.inc("support_auth_total", result="allowed" if ok else "denied")
    if not ok:
        raise HTTPException(
            status_code=401,
            detail="Требуется токен",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return reason


def rate_limit(request: Request) -> None:
    """Не даёт одному клиенту выжить процесс."""
    key = request.client.host if request.client else "unknown"
    allowed, wait = limiter.allow(key)
    if not allowed:
        metrics.inc("support_ratelimit_total", result="denied")
        raise HTTPException(
            status_code=429,
            detail="Слишком много запросов",
            headers={"Retry-After": str(max(1, int(wait + 0.999)))},
        )
    metrics.inc("support_ratelimit_total", result="allowed")


@app.middleware("http")
async def observe_requests(request: Request, call_next):
    """Request id, латентность и счётчики на каждый запрос."""
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        duration = time.perf_counter() - started
        metrics.observe("support_request_duration_seconds", duration, endpoint=request.url.path)
        metrics.inc("support_requests_total", endpoint=request.url.path, status="500")
        raise

    duration = time.perf_counter() - started
    metrics.observe("support_request_duration_seconds", duration, endpoint=request.url.path)
    metrics.inc("support_requests_total", endpoint=request.url.path, status=str(response.status_code))
    response.headers["x-request-id"] = request_id
    response.headers["x-response-time-ms"] = f"{duration * 1000:.1f}"
    return response


# --- Модели данных (Pydantic) ---
class ChatRequest(BaseModel):
    client_question: str = Field(min_length=1, max_length=4000)
    user_id: str = Field(default="anonymous", max_length=128)
    mode: str = "bank_support"
    account_info: str = Field(default="Нет данных", max_length=2000)

    @field_validator("mode")
    @classmethod
    def _validate_mode(cls, value: str) -> str:
        # Единственный источник правды — prompts.MODES, чтобы список режимов
        # не расходился между CLI и API.
        if value not in prompts.MODES:
            raise ValueError(
                f"Неизвестный режим: {value}. Доступно: {', '.join(prompts.MODES)}"
            )
        return value


class ChatResponse(BaseModel):
    search_query: str
    client_answer: str
    operator_note: str


# --- Эндпоинты ---
@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_token), Depends(rate_limit)])
def chat_endpoint(request: ChatRequest):
    """Основной эндпоинт для общения с ботом.

    Обычный def, а не async def: process_query блокирующий (requests + torch),
    поэтому FastAPI выполняет его в пуле потоков и не блокирует event loop.
    """
    if system is None:
        raise HTTPException(status_code=503, detail="Система еще загружается...")

    try:
        query, answer, note = system.process_query(
            request.user_id,
            request.mode,
            request.client_question,
            request.account_info,
        )
    except Exception:
        logger.exception("Ошибка при обработке запроса")
        raise HTTPException(status_code=500, detail="Внутренняя ошибка сервера")

    return ChatResponse(
        search_query=query,
        client_answer=answer,
        operator_note=note,
    )


class ClaimRequest(BaseModel):
    operator: str = Field(min_length=1, max_length=64)


class ResolveRequest(BaseModel):
    seconds: float | None = Field(default=None, ge=0)
    rating: float | None = Field(default=None, ge=0, le=5)


def require_operator(operator: str, token: str | None) -> None:
    """Проверка токена оператора, если OPERATOR_TOKENS задан."""
    tokens = operator_tokens()
    if not tokens:
        return

    expected = tokens.get(operator)
    if expected is None:
        raise HTTPException(status_code=403, detail="Оператор не зарегистрирован")
    if not token:
        raise HTTPException(status_code=401, detail="Нужен заголовок X-Operator-Token")
    if not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=403, detail="Неверный токен оператора")


def operator_tokens() -> dict[str, str]:
    """Пары «оператор=токен» из OPERATOR_TOKENS. Пусто — проверка выключена."""
    raw = os.getenv("OPERATOR_TOKENS", "").strip()
    if not raw:
        return {}

    tokens = {}
    for pair in raw.split(","):
        if "=" in pair:
            name, token = pair.split("=", 1)
            if name.strip() and token.strip():
                tokens[name.strip()] = token.strip()
    return tokens


@app.get("/escalations", dependencies=[Depends(require_token)])
def escalations_list(status: str | None = None):
    """Очередь разговоров, которые бот не смог закрыть сам.

    Для каждой ждущей эскалации считается топ-3 кандидатов по стоимости:
    навык, ожидание, риск плохой пары.
    """
    queue = getattr(system, "escalations", None)
    if queue is None:
        return {"items": [], "stats": {"queued": 0, "claimed": 0, "by_reason": {}}}

    pool = getattr(system, "operators", None)
    items = []
    for item in queue.list(status):
        data = item.as_dict()
        data["candidates"] = pool.suggest(item) if pool is not None else []
        items.append(data)

    return {"items": items, "stats": queue.stats()}


@app.post("/escalations/{escalation_id}/claim", dependencies=[Depends(require_token)])
def escalations_claim(
    escalation_id: str,
    payload: ClaimRequest,
    x_operator_token: str | None = Header(default=None),
):
    """Взять эскалацию в работу.

    401 — включён OPERATOR_TOKENS, а токен оператора не передан; 403 — токен не
    тот или оператор не зарегистрирован; 404 — нет такой эскалации; 409 — уже
    забрали или это плохая пара (злой клиент и оператор без запаса сил).
    """
    queue = getattr(system, "escalations", None)
    if queue is None:
        raise HTTPException(status_code=503, detail="Очередь недоступна")

    require_operator(payload.operator, x_operator_token)

    escalation = queue.get(escalation_id)
    if escalation is None:
        raise HTTPException(status_code=404, detail="Эскалация не найдена")

    pool = getattr(system, "operators", None)
    if pool is not None:
        allowed, reason = pool.allow(escalation, payload.operator)
        if not allowed:
            status_code = 422 if "нет такого оператора" in reason else 409
            raise HTTPException(status_code=status_code, detail=reason)

    claimed = queue.claim(escalation_id, payload.operator)
    if claimed is None:
        raise HTTPException(status_code=409, detail="Эскалацию уже забрали")

    if pool is not None:
        pool.claim(payload.operator, claimed.tone)

    return claimed.as_dict()


@app.post("/escalations/{escalation_id}/resolve", dependencies=[Depends(require_token)])
def escalations_resolve(
    escalation_id: str,
    payload: ResolveRequest,
    x_operator_token: str | None = Header(default=None),
):
    """Закрыть эскалацию. Время и оценка клиента идут в нагрузку оператора."""
    queue = getattr(system, "escalations", None)
    if queue is None:
        raise HTTPException(status_code=503, detail="Очередь недоступна")

    existing = queue.get(escalation_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Эскалация не найдена")
    if existing.operator:
        require_operator(existing.operator, x_operator_token)

    resolved = queue.resolve(escalation_id, payload.seconds, payload.rating)
    if resolved is None:
        raise HTTPException(status_code=409, detail="Эскалация не взята")

    pool = getattr(system, "operators", None)
    if pool is not None and resolved.operator:
        seconds = payload.seconds
        if seconds is None and resolved.claimed_at is not None and resolved.resolved_at is not None:
            seconds = resolved.resolved_at - resolved.claimed_at
        pool.record_resolve(resolved.operator, seconds or 0.0, resolved.rating)

    return resolved.as_dict()


@app.post("/escalations/{escalation_id}/return", dependencies=[Depends(require_token)])
def escalations_return(
    escalation_id: str,
    payload: ClaimRequest,
    x_operator_token: str | None = Header(default=None),
):
    """Вернуть эскалацию в очередь: считается как невзятая."""
    queue = getattr(system, "escalations", None)
    if queue is None:
        raise HTTPException(status_code=503, detail="Очередь недоступна")

    require_operator(payload.operator, x_operator_token)

    returned = queue.hand_back(escalation_id)
    if returned is None:
        raise HTTPException(status_code=409, detail="Эскалация не взята или не найдена")

    pool = getattr(system, "operators", None)
    if pool is not None:
        pool.record_handback(payload.operator)

    return returned.as_dict()


@app.get("/modes")
def modes():
    """Список доступных режимов (для клиента/Telegram-бота)."""
    return {key: data["name"] for key, data in prompts.MODES.items()}


@app.get("/metrics", dependencies=[Depends(require_token)])
def metrics_endpoint():
    """Метрики в текстовом формате Prometheus."""
    return PlainTextResponse(metrics.render(), media_type=metrics.CONTENT_TYPE)


@app.get("/health")
def health_check():
    """Проверка зависимостей: без базы отвечать нечем, без модели — только быстрый путь."""
    loaded = system is not None
    checks = {
        "knowledge_base": bool(loaded and getattr(system.rag, "chunks", None)),
        "ollama": ollama_alive() if loaded else False,
    }
    status, code = health.status_from(checks)

    return JSONResponse(
        {
            "status": status,
            "system_loaded": loaded,
            "checks": checks,
        },
        status_code=code,
    )
