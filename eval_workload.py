# eval_workload.py
"""Связь дрейфа времени ответа с оценками клиентов на внешнем датасете.

Вопрос: измеряет ли наша модель нагрузки что-то реальное? Мы считаем
`capacity` из дрейфа, доли тяжёлых, отказов и CSAT. Круговую проверку не
делаем: CSAT уже входит в формулу, коррелировать его с собой бессмысленно.
Проверяем только дрейф — он считается из времени ответа, а оценка независима.

Запуск (нужен CSV с полями Agent_name, Issue_reported at, issue_responded,
CSAT Score — например sharmila122125/customer-support-csat, Apache-2.0):

    py -3.12 eval_workload.py --path путь/к/файлу.csv

Что показал прогон на 85 907 строках: корреляция Спирмена **0.00**, средний
CSAT у «замедлившихся» и у «в норме» одинаковый (4.29 против 4.29). То есть на
этих данных дрейф не связан с оценкой.

Почему это не приговор модели: датасет почти наверняка синтетический — 1371
агент за 35 дней, а поле `agent_performance_score` равно 80 во всех 85 907
строках, то есть не несёт информации. Отрицательный результат здесь говорит о
данных, а не о жизни. Для настоящей проверки нужны реальные агенты за месяцы,
и это внутренние данные банка, а не публичный датасет.
"""
import argparse
import csv
import statistics
from collections import defaultdict
from datetime import datetime

SHORT_WINDOW = 2 * 3600
MIN_ROWS = 50
MIN_RECENT = 3


def parse_moment(text: str):
    try:
        return datetime.strptime((text or "").strip(), "%d/%m/%Y %H:%M")
    except ValueError:
        return None


def spearman(left, right) -> float:
    """Ранговая корреляция без внешних библиотек."""
    def ranks(values):
        order = sorted(range(len(values)), key=lambda index: values[index])
        result = [0.0] * len(values)
        for rank, index in enumerate(order):
            result[index] = rank + 1
        return result

    count = len(left)
    if count < 3:
        return 0.0

    rx, ry = ranks(left), ranks(right)
    mean_x = sum(rx) / count
    mean_y = sum(ry) / count
    numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry))
    denominator = (
        sum((a - mean_x) ** 2 for a in rx) * sum((b - mean_y) ** 2 for b in ry)
    ) ** 0.5
    return numerator / denominator if denominator else 0.0


def collect(path: str):
    """Задачи по агентам: (момент, секунды до ответа, оценка)."""
    per_agent = defaultdict(list)
    used = 0

    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            reported = parse_moment(row.get("Issue_reported at", ""))
            responded = parse_moment(row.get("issue_responded", ""))
            agent = (row.get("Agent_name") or "").strip()

            try:
                score = float(row.get("CSAT Score") or "")
            except ValueError:
                continue

            if not reported or not responded or not agent:
                continue

            seconds = (responded - reported).total_seconds()
            if not 0 <= seconds <= 24 * 3600:
                # Ответы раньше вопроса и суточные зависания — мусор разметки.
                continue

            per_agent[agent].append((reported.timestamp(), seconds, score))
            used += 1

    return per_agent, used


def validate(per_agent) -> dict:
    drifts, ratings = [], []

    for events in per_agent.values():
        if len(events) < MIN_ROWS:
            continue

        now = max(moment for moment, _, _ in events)
        recent = [seconds for moment, seconds, _ in events if now - moment <= SHORT_WINDOW]
        base = [seconds for _, seconds, _ in events]
        if len(recent) < MIN_RECENT:
            continue

        normal = statistics.median(base)
        if normal <= 0:
            continue

        drifts.append(min(3.0, statistics.median(recent) / normal))
        ratings.append(statistics.mean(score for _, _, score in events))

    slow = [rating for drift, rating in zip(drifts, ratings) if drift > 1.2]
    steady = [rating for drift, rating in zip(drifts, ratings) if drift <= 1.2]

    return {
        "agents": len(drifts),
        "correlation": round(spearman(drifts, ratings), 3),
        "slow_agents": len(slow),
        "slow_csat": round(statistics.mean(slow), 2) if slow else None,
        "steady_agents": len(steady),
        "steady_csat": round(statistics.mean(steady), 2) if steady else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Связь дрейфа времени ответа с CSAT")
    parser.add_argument("--path", required=True)
    args = parser.parse_args()

    per_agent, used = collect(args.path)
    result = validate(per_agent)

    print(f"использовано строк: {used}")
    print(f"агентов: {len(per_agent)}")
    print(f"агентов с достаточной историей: {result['agents']}")
    print(f"корреляция дрейф × CSAT: {result['correlation']:+.2f}")

    if result["slow_agents"] and result["steady_agents"]:
        print(
            f"медленнее нормы на 20%+: {result['slow_agents']} агентов, "
            f"CSAT {result['slow_csat']:.2f}"
        )
        print(
            f"в норме: {result['steady_agents']} агентов, CSAT {result['steady_csat']:.2f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
