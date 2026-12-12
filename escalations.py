# escalations.py
"""Очередь эскалаций: бот не смог — разговор уходит оператору.

Бот умеет отказываться (инъекция, отравленный контекст, аудитор забраковал,
фильтр заблокировал). Раньше в этих случаях он писал заметку и всё. Теперь
создаётся запись в очереди, у неё есть идентификатор, и оператор может её взять.

Тон и тема считаются здесь же, без модели: капс, восклицания, известные
ругательства и ключевые слова. Это грубо, зато предсказуемо и объяснимо —
оператору показывают не «модель решила, что клиент злой», а конкретный признак.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

# Причина эскалации и её приоритет: чем выше, тем раньше берут.
REASONS = {
    "injection": 3,
    "poisoned_context": 3,
    "filter_block": 2,
    "auditor_rejected": 1,
    "no_context": 1,
}

# Нецензурная лексика как признак тона. Список короткий и намеренно грубый:
# он не пытается понять эмоцию, он ловит очевидное.
PROFANITY = (
    "бляд", "хуй", "хуе", "хуё", "пизд", "ебан", "ебал", "сука", "нахуй", "мудак", "долбо", "охрен",
)

TOPIC_KEYWORDS = {
    "arrest": ("арест", "пристав", "фссп", "взыскан", "ограничен"),
    "payout": ("зарплат", "выплат", "удерж", "доход", "пособие"),
    "refund": ("возврат", "верн", "ошибочн", "перевод", "списан"),
    "card": ("карт", "блокир", "счёт", "счет", "платеж"),
}

# Восстановление запаса сил: полный с нуля — за десять минут простоя.
# В симуляторе это было, в сервисе не было, и оператор «выгорал» навсегда.
RECOVERY_PER_MINUTE = 0.1


def estimate_tone(text: str) -> float:
    """0 — спокойно, 1 — агрессия. Детерминированно и объяснимо."""
    if not text:
        return 0.0

    words = [word for word in text.split() if len(word) > 2]
    caps = sum(1 for word in words if word.isupper()) / len(words) if words else 0.0
    exclaims = min(1.0, text.count("!") / 3)
    lowered = text.lower()
    profane = 1.0 if any(word in lowered for word in PROFANITY) else 0.0

    return round(min(1.0, 0.5 * profane + 0.4 * caps + 0.3 * exclaims), 2)


def infer_topic(mode: str, text: str) -> str:
    """Тема разговора: пицца целиком, банк — по ключевым словам."""
    if (mode or "").startswith("pizza"):
        return "pizza"

    lowered = (text or "").lower()
    for topic, keywords in TOPIC_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return topic
    return "bank"


@dataclass
class OperatorPool:
    """Пул операторов для подсказки: кого предлагать и кому нельзя.

    Это демонстрационный пул: компетенции и запас сил заданы, а не измерены.
    В бою здесь была бы загрузка из системы операторов.
    """

    clock: object = time.monotonic
    operators: dict = field(default_factory=dict)

    def add(self, operator) -> None:
        self.operators[operator.id] = operator

    def get(self, operator_id: str):
        return self.operators.get(operator_id)

    def list(self) -> list:
        return sorted(self.operators.values(), key=lambda operator: operator.id)

    def recover(self) -> None:
        """Вернуть силы за время простоя. Вызывается перед подсказкой и взятием."""
        now = self.clock()
        for operator in self.operators.values():
            # Оператор, который ещё ничего не брал, не «отдыхал»: иначе первое
            # же восстановление считает простоем всё время с начала загрузки.
            if operator.capacity >= 1.0 or operator.last_activity is None:
                operator.recovered_at = now
                continue

            since = max(operator.last_activity, operator.recovered_at)
            minutes = max(0.0, (now - since) / 60.0)
            operator.capacity = min(1.0, operator.capacity + RECOVERY_PER_MINUTE * minutes)
            operator.recovered_at = now

    def _task(self, escalation: Escalation):
        from escalation import Task

        return Task(
            id=escalation.id,
            topic=escalation.topic,
            tone=escalation.tone,
            arrived=escalation.created_at,
        )

    def suggest(self, escalation: Escalation, limit: int = 3) -> list[dict]:
        """Топ кандидатов с ценой. Пусто — если все варианты запрещены."""
        from escalation import candidates

        self.recover()
        task = self._task(escalation)
        return [
            {"operator": operator_id, "cost": value}
            for operator_id, value in candidates(task, self.list(), self.clock(), limit)
        ]

    def allow(self, escalation: Escalation, operator_id: str) -> tuple[bool, str]:
        """Можно ли отдать эту эскалацию этому оператору."""
        from escalation import cost

        self.recover()
        operator = self.get(operator_id)
        if operator is None:
            return False, "нет такого оператора"
        if cost(self._task(escalation), operator, self.clock()) == float("inf"):
            return False, "плохая пара: злой клиент и оператор без запаса сил"
        return True, ""

    def consume(self, operator_id: str, tone: float) -> None:
        """После взятия запас сил падает: тяжёлый клиент дороже."""
        operator = self.get(operator_id)
        if operator is None:
            return
        operator.capacity = max(0.0, operator.capacity - (0.30 if tone >= 0.7 else 0.10))
        operator.handled += 1
        operator.last_activity = self.clock()


def demo_pool(count: int = 6) -> OperatorPool:
    """Демонстрационный пул: у каждого один-два профильных навыка."""
    from escalation import Operator

    skills = [
        frozenset({"arrest", "payout"}),
        frozenset({"arrest"}),
        frozenset({"refund", "card"}),
        frozenset({"card"}),
        frozenset({"pizza"}),
        frozenset({"bank", "payout"}),
    ]
    pool = OperatorPool()
    for index in range(count):
        pool.add(
            Operator(id=f"op{index + 1}", skills=skills[index % len(skills)])
        )
    return pool


@dataclass
class Escalation:
    id: str
    reason: str
    topic: str
    tone: float
    priority: int
    created_at: float
    status: str = "queued"
    operator: str | None = None
    claimed_at: float | None = None

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "reason": self.reason,
            "topic": self.topic,
            "tone": self.tone,
            "priority": self.priority,
            "status": self.status,
            "operator": self.operator,
        }


@dataclass
class EscalationQueue:
    """Очередь в памяти. Для демо и тестов; в бою здесь была бы таблица."""

    clock: object = time.monotonic
    limit: int = 500
    _items: dict = field(default_factory=dict)
    _order: list = field(default_factory=list)
    _lock: object = field(default_factory=threading.Lock)
    _seq: int = 0

    def create(self, reason: str, topic: str, tone: float) -> Escalation:
        with self._lock:
            self._seq += 1
            escalation = Escalation(
                id=f"e-{self._seq:04d}",
                reason=reason,
                topic=topic,
                tone=tone,
                priority=REASONS.get(reason, 1),
                created_at=self.clock(),
            )
            self._items[escalation.id] = escalation
            self._order.append(escalation.id)

            # Держим размер: старые закрытые записи не нужны бесконечно.
            if len(self._order) > self.limit:
                oldest = self._order.pop(0)
                self._items.pop(oldest, None)

            return escalation

    def list(self, status: str | None = None) -> list[Escalation]:
        with self._lock:
            items = [self._items[eid] for eid in self._order if eid in self._items]

        if status:
            items = [item for item in items if item.status == status]

        # Сначала срочные, потом старые: так их и берут.
        return sorted(items, key=lambda item: (-item.priority, item.created_at))

    def get(self, escalation_id: str) -> Escalation | None:
        with self._lock:
            return self._items.get(escalation_id)

    def claim(self, escalation_id: str, operator: str) -> Escalation | None:
        """Взять задачу. None — если её нет или её уже забрали."""
        with self._lock:
            escalation = self._items.get(escalation_id)
            if escalation is None or escalation.status != "queued":
                return None
            escalation.status = "claimed"
            escalation.operator = operator
            escalation.claimed_at = self.clock()
            return escalation

    def stats(self) -> dict:
        with self._lock:
            items = list(self._items.values())

        now = self.clock()
        queued = [item for item in items if item.status == "queued"]
        return {
            "queued": len(queued),
            "claimed": sum(1 for item in items if item.status == "claimed"),
            "oldest_wait_seconds": round(max((now - item.created_at for item in queued), default=0.0), 1),
            "by_reason": {
                reason: sum(1 for item in items if item.reason == reason)
                for reason in REASONS
            },
        }

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._order.clear()
            self._seq = 0
