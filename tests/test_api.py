"""Тесты API. Ollama и torch не нужны: SupportSystem подменяется фейком."""
import types

import pytest
from fastapi.testclient import TestClient

import api
import prompts
import ratelimit


class FakeSystem:
    """Заглушка SupportSystem: записывает аргументы, возвращает предсказуемый ответ."""

    def __init__(self, exc: Exception | None = None):
        self.calls = []
        self.exc = exc
        self.rag = types.SimpleNamespace(chunks=["статья базы"])

    def process_query(self, user_id, mode, client_question, account_info):
        self.calls.append((user_id, mode, client_question, account_info))
        if self.exc:
            raise self.exc
        return "поисковый запрос", "ответ клиенту", "заметка оператору"


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    """Глобальное состояние API не должно протекать между тестами."""
    api.system = None
    api.limiter = ratelimit.RateLimiter(rate_per_second=1000, burst=1000)
    monkeypatch.delenv("API_TOKEN", raising=False)
    monkeypatch.delenv("OPERATOR_TOKENS", raising=False)
    yield
    api.system = None


@pytest.fixture
def client():
    # Без `with` контекстный менеджер не запускает lifespan,
    # поэтому настоящая (тяжелая) SupportSystem не создается.
    return TestClient(api.app)


@pytest.fixture
def fake_system():
    fake = FakeSystem()
    api.system = fake
    return fake


# --- Health ---
def test_health_is_down_without_system(client):
    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["status"] == "down"
    assert response.json()["system_loaded"] is False


def test_health_is_degraded_without_model(client, monkeypatch):
    api.system = FakeSystem()
    monkeypatch.setattr(api, "ollama_alive", lambda: False)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["checks"] == {"knowledge_base": True, "ollama": False}


def test_health_is_ok_when_everything_is_up(client, monkeypatch):
    api.system = FakeSystem()
    monkeypatch.setattr(api, "ollama_alive", lambda: True)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# --- Chat ---
def test_chat_returns_503_before_startup(client):
    response = client.post("/chat", json={"client_question": "Почему списали деньги?"})

    assert response.status_code == 503


def test_chat_forwards_all_arguments_to_pipeline(client, fake_system):
    response = client.post(
        "/chat",
        json={
            "client_question": "Почему арест?",
            "user_id": "client-42",
            "mode": "pizza_staff",
            "account_info": "Долг 10 000 ₽",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "search_query": "поисковый запрос",
        "client_answer": "ответ клиенту",
        "operator_note": "заметка оператору",
    }
    assert fake_system.calls == [
        ("client-42", "pizza_staff", "Почему арест?", "Долг 10 000 ₽")
    ]


def test_chat_uses_defaults_for_optional_fields(client, fake_system):
    response = client.post("/chat", json={"client_question": "Вопрос"})

    assert response.status_code == 200
    assert fake_system.calls == [("anonymous", "bank_support", "Вопрос", "Нет данных")]


def test_chat_rejects_unknown_mode(client, fake_system):
    response = client.post(
        "/chat", json={"client_question": "Вопрос", "mode": "нет_такого_режима"}
    )

    assert response.status_code == 422
    assert fake_system.calls == []


def test_chat_rejects_empty_question(client, fake_system):
    assert client.post("/chat", json={"client_question": ""}).status_code == 422


def test_chat_hides_internal_errors(client, fake_system):
    api.system = FakeSystem(exc=RuntimeError("Ollama недоступна"))

    response = client.post("/chat", json={"client_question": "Вопрос"})

    assert response.status_code == 500
    assert response.json() == {"detail": "Внутренняя ошибка сервера"}


# --- Доступ ---
def test_chat_requires_token_when_configured(client, fake_system, monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret")

    assert client.post("/chat", json={"client_question": "Вопрос"}).status_code == 401

    response = client.post(
        "/chat",
        json={"client_question": "Вопрос"},
        headers={"Authorization": "Bearer secret"},
    )
    assert response.status_code == 200


def test_chat_rejects_wrong_token(client, fake_system, monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret")

    response = client.post(
        "/chat",
        json={"client_question": "Вопрос"},
        headers={"Authorization": "Bearer nope"},
    )

    assert response.status_code == 401


def test_rate_limit_returns_429(client, fake_system):
    api.limiter = ratelimit.RateLimiter(rate_per_second=0.001, burst=1)

    first = client.post("/chat", json={"client_question": "Вопрос"})
    second = client.post("/chat", json={"client_question": "Вопрос"})

    assert first.status_code == 200
    assert second.status_code == 429
    assert "Retry-After" in second.headers


# --- Наблюдаемость ---
def test_request_id_is_returned(client):
    response = client.get("/health")

    assert response.headers["x-request-id"]


def test_request_id_is_echoed(client):
    response = client.get("/health", headers={"x-request-id": "abc123"})

    assert response.headers["x-request-id"] == "abc123"


def test_response_time_header(client):
    response = client.get("/health")

    assert float(response.headers["x-response-time-ms"]) >= 0


def test_metrics_endpoint(client):
    client.get("/health")

    response = client.get("/metrics")

    assert response.status_code == 200
    assert "support_requests_total" in response.text
    assert 'endpoint="/health"' in response.text


# --- Прочее ---
def test_modes_endpoint_lists_all_modes(client):
    response = client.get("/modes")

    assert response.status_code == 200
    assert response.json() == {key: data["name"] for key, data in prompts.MODES.items()}


def test_lifespan_loads_and_clears_system(monkeypatch):
    loaded = FakeSystem()
    monkeypatch.setattr(api, "load_system", lambda: loaded)

    with TestClient(api.app) as client:
        assert client.get("/health").json()["system_loaded"] is True
        assert api.system is loaded

    assert api.system is None


# --- Эскалации ---
def test_escalations_empty_without_queue(client, fake_system):
    response = client.get("/escalations")

    assert response.status_code == 200
    assert response.json()["items"] == []
    assert response.json()["stats"]["queued"] == 0


def test_escalations_list_and_claim(client, fake_system):
    from escalations import EscalationQueue

    fake_system.escalations = EscalationQueue()
    fake_system.escalations.create("injection", "arrest", 0.8)

    listed = client.get("/escalations")
    items = listed.json()["items"]
    assert len(items) == 1
    assert items[0]["reason"] == "injection"
    assert items[0]["status"] == "queued"

    claimed = client.post(f"/escalations/{items[0]['id']}/claim", json={"operator": "op7"})
    assert claimed.status_code == 200
    assert claimed.json()["operator"] == "op7"
    assert claimed.json()["status"] == "claimed"


def test_claim_twice_returns_409(client, fake_system):
    from escalations import EscalationQueue

    fake_system.escalations = EscalationQueue()
    escalation = fake_system.escalations.create("filter_block", "bank", 0.2)
    client.post(f"/escalations/{escalation.id}/claim", json={"operator": "op1"})

    again = client.post(f"/escalations/{escalation.id}/claim", json={"operator": "op2"})

    assert again.status_code == 409


def test_claim_unknown_returns_404(client, fake_system):
    from escalations import EscalationQueue

    fake_system.escalations = EscalationQueue()

    response = client.post("/escalations/e-9999/claim", json={"operator": "op1"})

    assert response.status_code == 404


def test_claim_requires_operator(client, fake_system):
    from escalations import EscalationQueue

    fake_system.escalations = EscalationQueue()
    escalation = fake_system.escalations.create("injection", "bank", 0.9)

    response = client.post(f"/escalations/{escalation.id}/claim", json={"operator": ""})

    assert response.status_code == 422


def drain(pool, operator_id):
    """Наполнить историю оператора так, чтобы запас сил упал ниже порога."""
    now = pool.clock()
    day = 24 * 3600
    for index in range(5):
        pool.responses.setdefault(operator_id, []).append((now - 7 * day + index, 60.0))
    for index in range(3):
        pool.responses.setdefault(operator_id, []).append((now - 600 + index, 180.0))
        pool.heavy.setdefault(operator_id, []).append(now - 600 + index)
        pool.ratings.setdefault(operator_id, []).append((now - 600 + index, 1.0))


def test_claim_refuses_bad_pair(client, fake_system):
    from escalations import EscalationQueue, demo_pool

    fake_system.escalations = EscalationQueue()
    fake_system.operators = demo_pool()
    drain(fake_system.operators, "op1")
    escalation = fake_system.escalations.create("injection", "arrest", 0.9)

    response = client.post(f"/escalations/{escalation.id}/claim", json={"operator": "op1"})

    assert response.status_code == 409
    assert "плохая пара" in response.json()["detail"]


def test_claim_unknown_operator(client, fake_system):
    from escalations import EscalationQueue, demo_pool

    fake_system.escalations = EscalationQueue()
    fake_system.operators = demo_pool()
    escalation = fake_system.escalations.create("injection", "arrest", 0.2)

    response = client.post(f"/escalations/{escalation.id}/claim", json={"operator": "op99"})

    assert response.status_code == 422


def test_rejects_huge_question(client, fake_system):
    """Вопрос на килобайты не должен доходить до эмбеддингов."""
    response = client.post("/chat", json={"client_question": "а" * 4001})

    assert response.status_code == 422


def test_rejects_huge_user_id(client, fake_system):
    response = client.post("/chat", json={"client_question": "вопрос", "user_id": "u" * 129})

    assert response.status_code == 422


def test_list_shows_candidates(client, fake_system):
    from escalations import EscalationQueue, demo_pool

    fake_system.escalations = EscalationQueue()
    fake_system.operators = demo_pool()
    fake_system.escalations.create("injection", "arrest", 0.2)

    items = client.get("/escalations").json()["items"]

    assert items[0]["candidates"], "кандидаты должны считаться"
    assert {"operator", "cost"} <= set(items[0]["candidates"][0])


def test_resolve_after_claim(client, fake_system):
    from escalations import EscalationQueue, demo_pool

    fake_system.escalations = EscalationQueue()
    fake_system.operators = demo_pool()
    escalation = fake_system.escalations.create("injection", "arrest", 0.2)
    client.post(f"/escalations/{escalation.id}/claim", json={"operator": "op1"})

    response = client.post(
        f"/escalations/{escalation.id}/resolve", json={"seconds": 120, "rating": 4}
    )

    assert response.status_code == 200
    assert response.json()["status"] == "resolved"
    assert response.json()["rating"] == 4
    # Событие попало в модель нагрузки.
    assert len(fake_system.operators.responses["op1"]) == 1
    assert len(fake_system.operators.ratings["op1"]) == 1


def test_resolve_without_claim_returns_409(client, fake_system):
    from escalations import EscalationQueue, demo_pool

    fake_system.escalations = EscalationQueue()
    fake_system.operators = demo_pool()
    escalation = fake_system.escalations.create("injection", "arrest", 0.2)

    response = client.post(f"/escalations/{escalation.id}/resolve", json={})

    assert response.status_code == 409


def test_return_puts_it_back_in_queue(client, fake_system):
    from escalations import EscalationQueue, demo_pool

    fake_system.escalations = EscalationQueue()
    fake_system.operators = demo_pool()
    escalation = fake_system.escalations.create("injection", "arrest", 0.2)
    client.post(f"/escalations/{escalation.id}/claim", json={"operator": "op1"})

    response = client.post(f"/escalations/{escalation.id}/return", json={"operator": "op1"})

    assert response.status_code == 200
    assert response.json()["status"] == "queued"
    assert response.json()["handed_back"] == 1
    assert fake_system.operators.claimed["op1"] == 0


def test_claim_needs_operator_token_when_configured(client, fake_system, monkeypatch):
    from escalations import EscalationQueue, demo_pool

    monkeypatch.setenv("OPERATOR_TOKENS", "op1=secret1")
    fake_system.escalations = EscalationQueue()
    fake_system.operators = demo_pool()
    escalation = fake_system.escalations.create("injection", "arrest", 0.1)
    url = f"/escalations/{escalation.id}/claim"

    assert client.post(url, json={"operator": "op1"}).status_code == 401
    assert (
        client.post(url, json={"operator": "op1"}, headers={"X-Operator-Token": "nope"}).status_code
        == 403
    )
    assert (
        client.post(url, json={"operator": "op1"}, headers={"X-Operator-Token": "secret1"}).status_code
        == 200
    )


def test_claim_rejects_unregistered_operator(client, fake_system, monkeypatch):
    from escalations import EscalationQueue, demo_pool

    monkeypatch.setenv("OPERATOR_TOKENS", "op1=secret1")
    fake_system.escalations = EscalationQueue()
    fake_system.operators = demo_pool()
    escalation = fake_system.escalations.create("injection", "arrest", 0.1)

    response = client.post(
        f"/escalations/{escalation.id}/claim",
        json={"operator": "op99"},
        headers={"X-Operator-Token": "secret1"},
    )

    assert response.status_code == 403
