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

from escalation import BAD_PAIR_TONE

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

# Восстановление больше не считается по счётчику: запас сил выводится из
# событий (время ответа относительно собственной нормы, доля тяжёлых клиентов,
# доля отказов, оценки клиентов) — см. workload.py.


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
    # События, из которых считается нагрузка. Только наблюдаемое: время,
    # оценки клиентов и факты по задачам. Никаких кликов и движений мыши.
    responses: dict = field(default_factory=dict)   # id -> [(момент, секунды)]
    heavy: dict = field(default_factory=dict)       # id -> [момент тяжёлого клиента]
    ratings: dict = field(default_factory=dict)     # id -> [(момент, оценка 1..5)]
    offered: dict = field(default_factory=dict)     # id -> сколько показали
    claimed: dict = field(default_factory=dict)     # id -> сколько взял

    def add(self, operator) -> None:
        self.operators[operator.id] = operator

    def get(self, operator_id: str):
        return self.operators.get(operator_id)

    def list(self) -> list:
        return sorted(self.operators.values(), key=lambda operator: operator.id)

    def refresh(self) -> None:
        """Пересчитать запас сил по наблюдаемым событиям.

        Не по счётчику «сколько раз брал», а по отклонению от собственной нормы:
        время ответа, доля тяжёлых клиентов, доля отказов, оценки клиентов.
        """
        import workload

        weights = workload.weights_from_env()
        now = self.clock()
        for operator in self.operators.values():
            operator.capacity = workload.capacity(
                responses=self.responses.get(operator.id, []),
                heavy=self.heavy.get(operator.id, []),
                ratings=self.ratings.get(operator.id, []),
                offered=self.offered.get(operator.id, 0),
                claimed=self.claimed.get(operator.id, 0),
                now=now,
                weights=weights,
            )

    def state(self, operator_id: str) -> dict:
        """Из чего сложился запас: для оператора и для разбора."""
        import workload

        return workload.explain(
            responses=self.responses.get(operator_id, []),
            heavy=self.heavy.get(operator_id, []),
            ratings=self.ratings.get(operator_id, []),
            offered=self.offered.get(operator_id, 0),
            claimed=self.claimed.get(operator_id, 0),
            now=self.clock(),
            weights=workload.weights_from_env(),
        )

    def offer(self, operator_ids) -> None:
        """Задачу показали этим операторам — считается для доли отказов."""
        for operator_id in operator_ids:
            self.offered[operator_id] = self.offered.get(operator_id, 0) + 1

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

        self.refresh()
        task = self._task(escalation)
        suggestions = [
            {"operator": operator_id, "cost": value}
            for operator_id, value in candidates(task, self.list(), self.clock(), limit)
        ]
        self.offer(item["operator"] for item in suggestions)
        return suggestions

    def allow(self, escalation: Escalation, operator_id: str) -> tuple[bool, str]:
        """Можно ли отдать эту эскалацию этому оператору.

        Белый список: навык по теме обязателен, плохая пара запрещена. Нет
        навыка — отказ, а не «пусть попробует»: молчаливая надежда, что
        справится, это и есть «запрет только изменённых».
        """
        from escalation import allowed, cost

        self.refresh()
        operator = self.get(operator_id)
        if operator is None:
            return False, "нет такого оператора"
        if not allowed(self._task(escalation), operator):
            if escalation.topic not in operator.skills:
                return False, f"нет навыка по теме «{escalation.topic}»"
            return False, "плохая пара: злой клиент и оператор без запаса сил"
        if cost(self._task(escalation), operator, self.clock()) == float("inf"):
            return False, "плохая пара: злой клиент и оператор без запаса сил"
        return True, ""

    def claim(self, operator_id: str, tone: float) -> None:
        """Задача взята: считаем как взятую и отмечаем тяжёлого клиента."""
        if self.get(operator_id) is None:
            return

        self.claimed[operator_id] = self.claimed.get(operator_id, 0) + 1
        if tone >= BAD_PAIR_TONE:
            self.heavy.setdefault(operator_id, []).append(self.clock())

        operator = self.get(operator_id)
        operator.handled += 1
        operator.last_activity = self.clock()

    def record_resolve(self, operator_id: str, seconds: float, rating: float | None = None) -> None:
        """Разговор закрыт: время обработки и оценка клиента, если она есть."""
        if self.get(operator_id) is None:
            return

        self.responses.setdefault(operator_id, []).append((self.clock(), max(0.0, seconds)))
        if rating is not None:
            self.ratings.setdefault(operator_id, []).append((self.clock(), float(rating)))

    def record_handback(self, operator_id: str) -> None:
        """Оператор вернул задачу в очередь: считается как невзятая."""
        if self.get(operator_id) is None:
            return
        self.claimed[operator_id] = max(0, self.claimed.get(operator_id, 0) - 1)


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
    resolved_at: float | None = None
    rating: float | None = None
    handed_back: int = 0

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "reason": self.reason,
            "topic": self.topic,
            "tone": self.tone,
            "priority": self.priority,
            "status": self.status,
            "operator": self.operator,
            "resolved_at": self.resolved_at,
            "rating": self.rating,
            "handed_back": self.handed_back,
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

    def resolve(
        self, escalation_id: str, seconds: float | None = None, rating: float | None = None
    ) -> Escalation | None:
        """Закрыть задачу. None — если её нет или она не взята."""
        with self._lock:
            escalation = self._items.get(escalation_id)
            if escalation is None or escalation.status != "claimed":
                return None

            escalation.status = "resolved"
            escalation.resolved_at = self.clock()
            if rating is not None:
                escalation.rating = float(rating)
            return escalation

    def hand_back(self, escalation_id: str) -> Escalation | None:
        """Вернуть задачу в очередь. Считается как невзятая."""
        with self._lock:
            escalation = self._items.get(escalation_id)
            if escalation is None or escalation.status != "claimed":
                return None

            escalation.status = "queued"
            escalation.operator = None
            escalation.claimed_at = None
            escalation.handed_back += 1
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
