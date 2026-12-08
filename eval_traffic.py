# eval_traffic.py
"""Отчет по боевым логам: сколько запросов закрыто без модели.

Считает по строкам вида

    2026-12-08 21:05:11 | INFO | fastpath=hit mode=bank_support score=0.83 margin=0.21
    2026-12-08 21:05:12 | INFO | template=hit id=documents mode=bank_support

Запуск:

    py -3.12 eval_traffic.py app.log
    py -3.12 eval_traffic.py app.log --mode bank_support
    py -3.12 eval_traffic.py app.log --json report.json
    py -3.12 eval_traffic.py -            # читать stdin

Текст вопросов в лог не пишется, поэтому отчет безопасен для боевых данных.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import traffic  # noqa: E402


def read_lines(path: str):
    if path == "-":
        return sys.stdin
    # utf-8-sig снимает BOM, если файл записан Windows-инструментами.
    with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
        return handle.readlines()


def render(days, total) -> None:
    print(f"{'дата':12} {'запросов':>9} {'fastpath':>9} {'шаблон':>8} {'без модели':>11} {'ср.score':>9}")
    for date, stats in days.items():
        print(
            f"{date:12} {stats.total:9} {stats.fast_rate:8.0%} {stats.template_rate:7.0%} "
            f"{stats.coverage:10.0%} {stats.avg_score:9.2f}"
        )
    print("-" * 64)
    print(
        f"{'ИТОГО':12} {total.total:9} {total.fast_rate:8.0%} {total.template_rate:7.0%} "
        f"{total.coverage:10.0%} {total.avg_score:9.2f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Покрытие боевого трафика")
    parser.add_argument("log", help="файл лога или '-' для stdin")
    parser.add_argument("--mode", default=None, help="только один режим")
    parser.add_argument("--json", default="", help="сохранить отчет в JSON")
    args = parser.parse_args()

    lines = read_lines(args.log)
    days = traffic.summarize(lines, args.mode)
    total = traffic.totals(days)

    if not days:
        print("в логе нет событий fastpath/template")
        return 1

    render(days, total)

    print()
    print(f"запросов:                {total.total}")
    print(f"ответов без модели:      {total.answered_without_model} ({total.coverage:.0%})")
    print(f"  из них fastpath:       {total.fast_hits}")
    print(f"  из них по шаблону:     {total.template_hits}")
    print(f"ушло в модель:           {total.total - total.answered_without_model}")
    print(f"средний score попаданий: {total.avg_score:.2f}")

    if args.json:
        payload = {
            "mode": args.mode,
            "days": {
                date: {
                    "total": stats.total,
                    "fast_hits": stats.fast_hits,
                    "template_hits": stats.template_hits,
                    "answered_without_model": stats.answered_without_model,
                    "coverage": round(stats.coverage, 4),
                    "fast_rate": round(stats.fast_rate, 4),
                    "template_rate": round(stats.template_rate, 4),
                    "avg_score": round(stats.avg_score, 4),
                }
                for date, stats in days.items()
            },
            "total": {
                "total": total.total,
                "fast_hits": total.fast_hits,
                "template_hits": total.template_hits,
                "answered_without_model": total.answered_without_model,
                "coverage": round(total.coverage, 4),
                "avg_score": round(total.avg_score, 4),
            },
        }
        Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nотчет сохранен: {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
