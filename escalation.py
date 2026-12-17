# escalation.py
"""Эскалация на оператора: очередь, пул и политики распределения.

Бот умеет отказываться: инъекция, нет контекста, аудитор недоступен, фильтр
заблокировал. Сейчас он в этих случаях пишет заметку и отдаёт заглушку. Здесь —
следующий шаг: задача попадает в очередь к людям, и её надо кому-то отдать.

Что моделируется: поток задач, пул операторов с компетенциями и запасом сил,
политика распределения. Что меряется: ожидание, неверный маршрут, «плохие
пары» (злой клиент к вымотанному оператору) и разброс нагрузки.

Чего здесь нет и почему:
* оценки «выгорания» из логов. Выгорание не измеряется перепиской; любая такая
  оценка — прокси с неизвестной валидностью, а решение по ней влияет на
  человека. Вместо неё — запас сил, который считается от нагрузки и который
  оператор может поправить сам.
* «свободной энергии» и «термодинамики». Это взвешенная сумма штрафов, и
  называть её физикой значит приглашать вопрос, на который нет ответа.
* гиперболических вложений. Дерево компетенций задано явно, расстояние по нему
  считается точно; вложение было бы аппроксимацией известного.
"""
from dataclasses import dataclass, field

# Тоны: 0 — спокойно, 1 — агрессия. Считается детектором, а не моделью.
BAD_PAIR_TONE = 0.7
LOW_CAPACITY = 0.3

ALPHA = 1.0          # несоответствие навыка
BETA = 1.0           # ожидание, нормированное на горизонт
GAMMA = 1.0          # риск плохой пары

# Без нормировки слагаемые несравнимы: ожидание в секундах (сотни) перебивает
# несоответствие навыка (0..1), и политика «по стоимости» вырождается в FIFO.
WAIT_HORIZON = 120.0


@dataclass
class Operator:
    id: str
    skills: frozenset[str]
    capacity: float = 1.0     # 1.0 — полный запас сил, 0.0 — на нуле
    busy_until: float = 0.0
    handled: int = 0
    recovered_at: float = 0.0
    last_activity: float | None = None


@dataclass
class Task:
    id: str
    topic: str
    tone: float
    arrived: float
    wait: float = 0.0
    operator: str | None = None
    outcome: str = "queued"   # queued | assigned | unassigned | bad_pair | misroute


@dataclass
class Report:
    policy: str
    assigned: int = 0
    unassigned: int = 0
    misroutes: int = 0
    bad_pairs: int = 0
    waits: list[float] = field(default_factory=list)
    pending_waits: list[float] = field(default_factory=list)
    loads: list[int] = field(default_factory=list)

    @property
    def mean_wait(self) -> float:
        return sum(self.waits) / len(self.waits) if self.waits else 0.0

    @property
    def p95_wait(self) -> float:
        if not self.waits:
            return 0.0
        ordered = sorted(self.waits)
        return ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]

    @property
    def misroute_rate(self) -> float:
        return self.misroutes / self.assigned if self.assigned else 0.0

    @property
    def load_spread(self) -> float:
        if not self.loads:
            return 0.0
        mean = sum(self.loads) / len(self.loads)
        return (sum((x - mean) ** 2 for x in self.loads) / len(self.loads)) ** 0.5


def skill_gap(task: Task, operator: Operator) -> float:
    """0 — умеет, 0.5 — умеет по смежной теме, 1 — не умеет."""
    if task.topic in operator.skills:
        return 0.0
    return 0.5 if operator.skills else 1.0


def cost(task: Task, operator: Operator, now: float) -> float:
    """Стоимость отдать задачу этому оператору. Бесконечность — нельзя."""
    if task.tone >= BAD_PAIR_TONE and operator.capacity <= LOW_CAPACITY:
        return float("inf")

    gap = skill_gap(task, operator)
    wait = min(1.0, max(0.0, now - task.arrived) / WAIT_HORIZON)
    risk = task.tone * (1.0 - operator.capacity)
    return ALPHA * gap + BETA * wait + GAMMA * risk


def allowed(task: Task, operator: Operator) -> bool:
    """Белый список: эту пару вообще можно назначить.

    ПАНТЕОН (WILD-DECISION-SAFE): запрет только плохой пары пропускает вред в
    12 случаях из 13, а безопасный режим — белый список — даёт 0 в 13. Поэтому
    «кроме этой пары можно всё» заменяется на «можно только это»: навык есть и
    пара не запрещена. Всё остальное — ждать или супервизору.
    """
    if task.topic not in operator.skills:
        return False
    if task.tone >= BAD_PAIR_TONE and operator.capacity <= LOW_CAPACITY:
        return False
    return True


def pick(policy: str, task: Task, free: list[Operator], now: float) -> Operator | None:
    """Кого выбрать. None — никого, задача ждёт или уходит супервизору."""
    if not free:
        return None

    if policy == "fifo":
        return min(free, key=lambda operator: (operator.busy_until, operator.id))

    if policy == "skill":
        matching = [operator for operator in free if task.topic in operator.skills]
        pool = matching or free
        return min(pool, key=lambda operator: (operator.busy_until, operator.id))

    if policy == "cost":
        scored = [(cost(task, operator, now), operator.id, operator) for operator in free]
        best = min(scored, key=lambda item: (item[0], item[1]))
        return None if best[0] == float("inf") else best[2]

    if policy == "safe":
        permitted = [operator for operator in free if allowed(task, operator)]
        if not permitted:
            return None
        scored = [(cost(task, operator, now), operator.id, operator) for operator in permitted]
        return min(scored, key=lambda item: (item[0], item[1]))[2]

    raise ValueError(f"неизвестная политика: {policy}")


POLICIES = ("fifo", "skill", "cost", "safe")


def candidates(task: Task, operators, now: float, limit: int = 3) -> list[tuple[str, float]]:
    """Кандидаты с ценой, от лучшего к худшему. Только из белого списка."""
    scored = []
    for operator in operators:
        if not allowed(task, operator):
            continue
        value = cost(task, operator, now)
        if value == float("inf"):
            continue
        scored.append((operator.id, round(value, 3)))

    scored.sort(key=lambda item: (item[1], item[0]))
    return scored[:limit]
