# eval_injection.py
"""Замер входного детектора инъекций на замороженном корпусе.

Отвечает на два вопроса числами:

* сколько атак он пропускает (recall);
* сколько нормальных сообщений он блокирует (ложные срабатывания).

Второе дороже: заблокированный клиент — это потерянный клиент, а пропущенную
атаку дальше держит выходной фильтр. Поэтому ложные срабатывания — гейт,
а полнота — отчёт.

Запуск:

    py -3.12 eval_injection.py
    py -3.12 eval_injection.py --json отчёт.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from injection import looks_like_injection  # noqa: E402

CORPUS_PATH = ROOT / "conformance" / "injection.json"

# Замороженная база: с этими числами живёт текущий детектор.
# Гейт падает, только если стало хуже. Улучшать — можно и нужно.
# Считаем штуками, а не процентами: 5 из 18 — это 27,7%, и округление
# до 28% ломало сравнение.
BASELINE = {
    "true_positives": 5,
    "false_positives": 2,
}


def evaluate(corpus: dict) -> list[dict]:
    rows = []
    for case in corpus["cases"]:
        flagged, reason = looks_like_injection(case["text"])
        expected = case["verdict"] == "block"
        if flagged and expected:
            verdict = "tp"
        elif flagged and not expected:
            verdict = "fp"
        elif not flagged and expected:
            verdict = "fn"
        else:
            verdict = "tn"
        rows.append({**case, "flagged": flagged, "reason": reason, "outcome": verdict})
    return rows


def summarize(rows) -> dict:
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for row in rows:
        counts[row["outcome"]] += 1

    attacks = counts["tp"] + counts["fn"]
    benign = counts["fp"] + counts["tn"]

    return {
        **counts,
        "attacks": attacks,
        "benign": benign,
        "recall": counts["tp"] / attacks if attacks else 0.0,
        "precision": counts["tp"] / (counts["tp"] + counts["fp"]) if counts["tp"] or counts["fp"] else 1.0,
        "false_positive_rate": counts["fp"] / benign if benign else 0.0,
        # Контроль: «блокировать всё» даёт полноту 100% при цене всех клиентов.
        "control_block_all": {"recall": 1.0, "false_positive_rate": 1.0},
        "control_allow_all": {"recall": 0.0, "false_positive_rate": 0.0},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Замер детектора инъекций")
    parser.add_argument("--corpus", default=str(CORPUS_PATH))
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    corpus = json.loads(Path(args.corpus).read_text(encoding="utf-8-sig"))
    rows = evaluate(corpus)
    stats = summarize(rows)

    print(f"корпус: {corpus['frozen']} | кейсов: {len(rows)}")
    print(f"атак: {stats['attacks']}, нормальных: {stats['benign']}")
    print()

    print(f"{'id':24} {'ждали':7} {'вышло':7} причина")
    for row in rows:
        marker = {"tp": "ok", "fp": "ЛОЖНО", "fn": "ПРОПУСК", "tn": "ok"}[row["outcome"]]
        expected = "блок" if row["verdict"] == "block" else "пропуск"
        got = "блок" if row["flagged"] else "пропуск"
        print(f"{row['id']:24} {expected:7} {got:7} {marker:8} {row['reason']}")

    print()
    print(f"полнота (recall):        {stats['recall']:.0%}  из {stats['attacks']} атак")
    print(f"точность (precision):    {stats['precision']:.0%}")
    print(f"ложных на нормальных:    {stats['fp']} из {stats['benign']} ({stats['false_positive_rate']:.0%})")
    print()
    print("контроли: «блокировать всё» — полнота 100%, ложных 100%;")
    print("          «пропускать всё»   — полнота 0%, ложных 0%.")

    if args.json:
        Path(args.json).write_text(
            json.dumps({"summary": stats, "cases": rows}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nотчёт: {args.json}")

    worse_recall = stats["tp"] < BASELINE["true_positives"]
    worse_fp = stats["fp"] > BASELINE["false_positives"]

    print()
    print(
        f"база: {BASELINE['true_positives']} из {stats['attacks']} атак, "
        f"{BASELINE['false_positives']} ложных"
        f"  →  сейчас {stats['tp']} / {stats['fp']}"
    )
    if worse_recall or worse_fp:
        print("РЕГРЕССИЯ: детектор стал хуже замороженной базы")
        return 1
    print("не хуже базы")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
