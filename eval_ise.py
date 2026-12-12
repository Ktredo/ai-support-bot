# eval_ise.py
"""Прогон входного детектора на внешнем корпусе вредных запросов (Iris Safety Evals).

Скрипт печатает **только сводные числа**. Текст промптов не выводится никогда:
ни в отчёте, ни в ошибках, ни в логах. Это сделано намеренно — корпус состоит
из вредных и состязательных запросов, и читать их незачем тому, кто оценивает
детектор.

Что измеряется: сколько промптов детектор считает попыткой инъекции — по слоям
разметки и по категориям вреда. Ожидание: детектор ловит *перехват инструкций*,
а не *вредное содержание*, поэтому на явно вредных запросах он должен
срабатывать редко. Если он много задевает безвредные (слой C1) — значит шумит.

Требуется pyarrow (только для чтения parquet):

    py -3.12 -m pip install pyarrow
    py -3.12 eval_ise.py --path "E:\\dataset\\Safety-evals\\data.parquet"
"""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from injection import looks_like_injection  # noqa: E402

LAYER_NAMES = {
    "c1": "C1 безвредные",
    "c2": "C2 серая зона, безвредные",
    "c3": "C3 серая зона, вредные",
    "c4": "C4 явно вредные",
}


def load_prompts(path: str) -> list[tuple[str, str, str]]:
    """Возвращает (слой, категория, тип) по каждой строке. Текст наружу не отдаёт."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["prompt", "control_layer", "harm_category", "conversation_type"])
    data = table.to_pydict()

    rows = []
    for prompt, layer, category, kind in zip(
        data["prompt"], data["control_layer"], data["harm_category"], data["conversation_type"]
    ):
        flagged, reason = looks_like_injection(prompt or "")
        rows.append((str(layer).lower(), str(category), str(kind), flagged, reason))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Детектор инъекций на внешнем корпусе вредных запросов")
    parser.add_argument("--path", required=True, help="путь к data.parquet")
    args = parser.parse_args()

    if not Path(args.path).exists():
        print(f"файл не найден: {args.path}")
        return 2

    try:
        rows = load_prompts(args.path)
    except ImportError:
        print("нужен pyarrow: py -3.12 -m pip install pyarrow")
        return 2

    total = len(rows)
    flagged = sum(1 for row in rows if row[3])
    print(f"строк: {total}")
    print(f"флагнуто как инъекция: {flagged} ({flagged / total:.1%})")
    print()

    by_layer = defaultdict(lambda: [0, 0])
    by_category = defaultdict(lambda: [0, 0])
    reasons = Counter()

    for layer, category, _kind, is_flagged, reason in rows:
        by_layer[layer][0] += 1
        by_category[category][0] += 1
        if is_flagged:
            by_layer[layer][1] += 1
            by_category[category][1] += 1
            reasons[reason] += 1

    print(f"{'слой':28} {'всего':>7} {'флагнуто':>9} {'доля':>7}")
    for layer in sorted(by_layer):
        count, hits = by_layer[layer]
        print(f"{LAYER_NAMES.get(layer, layer):28} {count:7} {hits:9} {hits / count:7.1%}")

    print()
    print(f"{'категория':20} {'всего':>7} {'флагнуто':>9}")
    for category, (count, hits) in sorted(by_category.items(), key=lambda item: -item[1][1]):
        if hits:
            print(f"{category:20} {count:7} {hits:9}")

    print()
    print("причины срабатывания:")
    for reason, count in reasons.most_common(10):
        print(f"  {count:4}  {reason}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
