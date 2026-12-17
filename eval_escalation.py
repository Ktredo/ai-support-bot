# eval_escalation.py
"""Сравнение политик распределения эскалаций на синтетическом потоке.

Три политики, один поток, четыре метрики. Задача не «найти лучшую», а увидеть
цену каждой: где выигрыш по ожиданию оплачен неверными маршрутами и разбросом
нагрузки.

Запуск:

    py -3.12 eval_escalation.py
    py -3.12 eval_escalation.py --tasks 600 --seed 3
"""
import argparse
import random
import statistics

import escalation as policy_lib
from escalation import BAD_PAIR_TONE, LOW_CAPACITY, POLICIES, Operator, Report, Task

TOPICS = ("arrest", "payout", "refund", "card")
SERVICE_MATCHED = 30.0
SERVICE_MISMATCH = 60.0
SLOW_PENALTY = 1.5


def make_operators(count: int, rng: random.Random) -> list[Operator]:
    operators = []
    for index in range(count):
        skills = frozenset(rng.sample(TOPICS, rng.randint(1, 2)))
        operators.append(Operator(id=f"op{index:02d}", skills=skills))
    return operators


def make_tasks(count: int, horizon: float, rng: random.Random) -> list[Task]:
    moments = sorted(rng.uniform(0, horizon) for _ in range(count))
    tasks = []
    for index, moment in enumerate(moments):
        # Пятая часть клиентов — злые. Без этого запрет плохих пар не срабатывает
        # никогда, и метрика «плохих 0» означает пустоту, а не качество.
        if rng.random() < 0.2:
            tone = round(rng.betavariate(6, 2), 2)
        else:
            tone = round(rng.betavariate(2, 6), 2)
        tasks.append(
            Task(
                id=f"t{index:04d}",
                topic=rng.choice(TOPICS),
                tone=tone,
                arrived=moment,
            )
        )
    return tasks


def service_time(task: Task, operator: Operator) -> float:
    base = SERVICE_MATCHED if task.topic in operator.skills else SERVICE_MISMATCH
    return base * (SLOW_PENALTY if operator.capacity <= LOW_CAPACITY else 1.0)


def simulate(policy: str, operators: list[Operator], tasks: list[Task]) -> Report:
    report = Report(policy=policy)
    pending: list[Task] = []
    index = 0
    now = 0.0
    finish_time = tasks[-1].arrived if tasks else 0.0

    while index < len(tasks) or pending:
        next_arrival = tasks[index].arrived if index < len(tasks) else float("inf")
        busy = [operator.busy_until for operator in operators if operator.busy_until > now]
        next_free = min(busy) if busy else float("inf")

        step = min(next_arrival, next_free)
        if step == float("inf"):
            # Никто не занят и никто не придёт: остаток очереди уходит супервизору.
            break
        if step > now:
            now = step

        while index < len(tasks) and tasks[index].arrived <= now:
            pending.append(tasks[index])
            index += 1

        # Восстановление запаса сил на простое.
        for operator in operators:
            if operator.busy_until <= now and operator.capacity < 1.0:
                operator.capacity = min(1.0, operator.capacity + 0.03)

        progress = False
        for task in sorted(pending, key=lambda item: item.arrived):
            free = [operator for operator in operators if operator.busy_until <= now]
            chosen = policy_lib.pick(policy, task, free, now)

            if chosen is None:
                if policy == "cost":
                    # Все варианты запрещены: ждём, пока кто-то освободится.
                    continue
                continue

            pending.remove(task)
            progress = True

            task.wait = now - task.arrived
            task.operator = chosen.id
            chosen.handled += 1
            chosen.recovered_at = now
            duration = service_time(task, chosen)
            chosen.busy_until = now + duration

            if task.tone >= BAD_PAIR_TONE and chosen.capacity <= LOW_CAPACITY:
                report.bad_pairs += 1
            if task.topic not in chosen.skills:
                report.misroutes += 1

            if task.tone >= BAD_PAIR_TONE:
                chosen.capacity = max(0.0, chosen.capacity - 0.30)
            else:
                chosen.capacity = max(0.0, chosen.capacity - 0.08)

            report.assigned += 1
            report.waits.append(task.wait)

        if not progress:
            # Никого не назначили: ждём следующего события, чтобы не зациклиться.
            if index >= len(tasks) and next_free == float("inf"):
                break

    report.unassigned = len(pending)
    # Невыполненные ждали до конца прогона: считать только назначенные — значит
    # выбирать лучших и хвалить политику, которая просто бросила трудные задачи.
    report.pending_waits = [max(0.0, now - task.arrived) for task in pending]
    report.loads = [operator.handled for operator in operators]
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Сравнение политик эскалации")
    parser.add_argument("--tasks", type=int, default=300)
    parser.add_argument("--operators", type=int, default=12)
    parser.add_argument("--horizon", type=float, default=900.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()

    base_operators = make_operators(args.operators, random.Random(args.seed))

    print(
        f"операторов: {args.operators}, горизонт: {args.horizon:.0f} с, "
        f"сидов: {args.seeds} (с {args.seed} по {args.seed + args.seeds - 1})"
    )
    print("политика имеет значение только там, где есть свободные руки: половина")
    print("прогона — выше ёмкости, половина — ниже.")
    print()

    header = (
        f"{'задач':>6} {'политика':9} {'ожидание':>16} {'из них >10м':>12} "
        f"{'не тот':>8} {'плохих':>8} {'брошено':>9}"
    )
    print(header)
    print("-" * len(header))

    for count in (args.tasks, args.tasks // 3):
        for policy_name in POLICIES:
            waits, p95s, misroutes, bad_pairs, unassigned, slow = [], [], [], [], [], []

            for offset in range(args.seeds):
                burst = make_tasks(count, args.horizon, random.Random(args.seed + 1 + offset))
                operators = [
                    Operator(id=operator.id, skills=operator.skills)
                    for operator in base_operators
                ]
                report = simulate(policy_name, operators, burst)
                everything = report.waits + report.pending_waits
                waits.append(statistics.mean(everything) if everything else 0.0)
                p95s.append(report.p95_wait)
                misroutes.append(report.misroute_rate)
                bad_pairs.append(report.bad_pairs)
                unassigned.append(report.unassigned)
                slow.append(sum(1 for value in everything if value > 600) / max(1, len(everything)))

            spread = statistics.stdev(waits) if len(waits) > 1 else 0.0
            wait_text = f"{statistics.mean(waits):7.1f}±{spread:<7.1f}"
            print(
                f"{count:6} {policy_name:9} {wait_text:>16} "
                f"{statistics.mean(slow):11.0%} {statistics.mean(misroutes):7.0%} "
                f"{statistics.mean(bad_pairs):8.1f} {statistics.mean(unassigned):9.1f}"
            )
        print()

    print("ожидание — секунды по всем задачам (брошенные ждут до конца), среднее±отклонение")
    print(">10м — доля задач, ждавших больше десяти минут: рост означает голодание")
    print("не тот — доля задач, ушедших оператору без нужного навыка")
    print("плохих — злой клиент к оператору с запасом сил ниже 0.3")
    print("брошено — сколько задач осталось без назначения к концу прогона")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
