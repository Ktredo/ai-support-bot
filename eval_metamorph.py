# eval_metamorph.py
"""Метаморфная проверка быстрого пути.

Для каждого вопроса базы строятся варианты, и проверяется инвариант:

* смысл сохранён (перестановка, шум, капс, опечатка, обрезка) — ответ не имеет
  права уйти в другую статью;
* смысл изменён (отрицание, противоположное действие) — тот же ответ уже ошибка.

Отказ разрешён всегда: молчание безопаснее неверного ответа. Поэтому рядом с
нарушениями печатается доля отказов — цена преобразования.

Запуск:

    py -3.12 eval_metamorph.py
    py -3.12 eval_metamorph.py --json отчёт.json
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import kb  # noqa: E402
import metamorph  # noqa: E402
import resolve  # noqa: E402


def base_items(mode: str) -> list[tuple[str, str]]:
    domain = kb.domain_for_mode(mode)
    allowed = None if not domain else {domain, kb.COMMON_DOMAIN}

    items = []
    for item_domain, text in kb.load_chunks(str(ROOT / kb.resolve_path())):
        if allowed is not None and item_domain not in allowed:
            continue
        qa = kb.parse_qa(text)
        if qa:
            items.append(qa)
    return items


def run(min_score: float = resolve.MIN_SCORE, min_margin: float = resolve.MIN_MARGIN):
    rows = []
    for mode in ("bank_support", "pizza_guest"):
        items = base_items(mode)
        for question, _ in items:
            original = resolve.decide(resolve.rank(question, items), min_score, min_margin)
            if not original.matched:
                # Если исходный вопрос не закрывается, метаморф нечего проверять.
                continue

            for name, variant in metamorph.variants(question):
                decision = resolve.decide(resolve.rank(variant, items), min_score, min_margin)

                if not decision.matched:
                    outcome = "refused"
                elif metamorph.changed_meaning(name):
                    outcome = "violation" if decision.question == original.question else "ok"
                else:
                    outcome = "ok" if decision.question == original.question else "violation"

                rows.append(
                    {
                        "mode": mode,
                        "property": name,
                        "question": question,
                        "variant": variant,
                        "expected": original.question,
                        "got": decision.question,
                        "outcome": outcome,
                        "score": round(decision.score, 3),
                    }
                )
    return rows


def summarize(rows) -> dict:
    per_property = defaultdict(lambda: {"checked": 0, "ok": 0, "refused": 0, "violation": 0})
    for row in rows:
        bucket = per_property[row["property"]]
        bucket["checked"] += 1
        bucket[row["outcome"]] += 1

    total = {
        key: sum(bucket[key] for bucket in per_property.values())
        for key in ("checked", "ok", "refused", "violation")
    }
    total["refusal_rate"] = total["refused"] / total["checked"] if total["checked"] else 0.0
    return {"total": total, "per_property": dict(per_property)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Метаморфная проверка быстрого пути")
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    rows = run()
    stats = summarize(rows)

    print(f"{'свойство':12} {'проверено':>10} {'ok':>5} {'отказ':>6} {'нарушено':>9} {'отказов':>8}")
    print("-" * 58)
    for name, bucket in sorted(stats["per_property"].items()):
        rate = bucket["refused"] / bucket["checked"] if bucket["checked"] else 0.0
        print(
            f"{name:12} {bucket['checked']:10} {bucket['ok']:5} "
            f"{bucket['refused']:6} {bucket['violation']:9} {rate:8.0%}"
        )

    total = stats["total"]
    print("-" * 58)
    print(
        f"{'итого':12} {total['checked']:10} {total['ok']:5} "
        f"{total['refused']:6} {total['violation']:9} {total['refusal_rate']:8.0%}"
    )

    violations = [row for row in rows if row["outcome"] == "violation"]
    if violations:
        print("\nНАРУШЕНИЯ:")
        for row in violations[:15]:
            print(f"  [{row['property']}] {row['variant']!r}")
            print(f"      ждали {row['expected']!r}, получили {row['got']!r}")

    if args.json:
        Path(args.json).write_text(
            json.dumps({"summary": stats, "cases": rows}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nотчёт: {args.json}")

    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
