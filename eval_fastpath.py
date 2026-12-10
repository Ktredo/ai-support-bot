# eval_fastpath.py
"""Замер быстрого пути на замороженном корпусе.

Отвечает на два вопроса числами:

* какую долю вопросов можно закрыть без модели;
* сколько раз быстрый путь ответил неверно (обязано быть 0).

Запуск:

    py -3.12 eval_fastpath.py            # прогон корпуса
    py -3.12 eval_fastpath.py --sweep    # подбор порога, таблица
    py -3.12 eval_fastpath.py --self     # верхняя граница: вопросы самой базы

Требуется только stdlib: ни Qdrant, ни эмбеддингов, ни Ollama.
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import kb  # noqa: E402
import resolve  # noqa: E402

KB_PATH = ROOT / kb.resolve_path()
CORPUS_PATH = ROOT / "conformance" / "fastpath.json"


def base_items(mode: str) -> list[tuple[str, str]]:
    """Пары (вопрос, ответ) из домена режима."""
    domain = kb.domain_for_mode(mode)
    allowed = None if not domain else {domain, kb.COMMON_DOMAIN}

    items: list[tuple[str, str]] = []
    for item_domain, text in kb.load_chunks(str(KB_PATH)):
        if allowed is not None and item_domain not in allowed:
            continue
        qa = kb.parse_qa(text)
        if qa:
            items.append(qa)
    return items


def classify(expect, decision) -> str:
    if expect is None:
        return "refused_ok" if not decision.matched else "wrong"
    if not decision.matched:
        return "miss"
    return "hit" if decision.question == expect else "wrong"


def run(corpus: dict, min_score: float, min_margin: float):
    rows = []
    known: dict[str, set[str]] = {}
    for case in corpus["cases"]:
        items = base_items(case["mode"])
        known.setdefault(case["mode"], set()).update(question for question, _ in items)

        candidates = resolve.rank(case["question"], items)
        decision = resolve.decide(candidates, min_score, min_margin)
        rows.append((case, decision, classify(case.get("expect"), decision)))
    return rows, known


def validate(rows, known) -> list[str]:
    """Ловит опечатки в корпусе: ожидание должно существовать в базе."""
    problems = []
    for case, _, _ in rows:
        expect = case.get("expect")
        if expect is not None and expect not in known.get(case["mode"], set()):
            problems.append(f"{case['id']}: ожидаемого вопроса нет в базе -> {expect!r}")
    return problems


def summarize(rows) -> dict:
    counts = {"hit": 0, "wrong": 0, "miss": 0, "refused_ok": 0}
    for _, _, verdict in rows:
        counts[verdict] += 1

    answerable = counts["hit"] + counts["wrong"] + counts["miss"]
    answered = counts["hit"] + counts["wrong"]
    return {
        **counts,
        "answerable": answerable,
        "coverage": counts["hit"] / answerable if answerable else 0.0,
        "precision": counts["hit"] / answered if answered else 1.0,
        "confidently_wrong": counts["wrong"],
        # Метрология: число не существует без положительных строк.
        # Ноль ошибок при нуле ответов — это не качество, а пустой арм.
        "positives": {"answered": answered, "answerable": answerable},
        "vacuity": {
            "precision": answered == 0,
            "coverage": answerable == 0,
        },
    }


def random_control(corpus, seed: int = 0) -> tuple[int, int]:
    """Контроль: случайная статья базы вместо поиска.

    Если быстрый путь не лучше случайного выбора, он ничего не измеряет.
    Без контроля «100% покрытия» — число без знаменателя.
    """
    rng = random.Random(seed)
    hit = answered = 0
    for case in corpus["cases"]:
        expect = case.get("expect")
        if expect is None:
            continue
        questions = [question for question, _ in base_items(case["mode"])]
        if not questions:
            continue
        answered += 1
        if rng.choice(questions) == expect:
            hit += 1
    return hit, answered


def sweep(rows_factory, thresholds) -> list[tuple[float, dict]]:
    table = []
    for threshold in thresholds:
        rows, _ = rows_factory(threshold)
        table.append((threshold, summarize(rows)))
    return table


def render(rows) -> None:
    print(f"{'id':24} {'вердикт':11} {'score':>6} {'зазор':>6}  причина")
    for case, decision, verdict in rows:
        marker = {"hit": "ok", "wrong": "ОШИБКА", "miss": "отказ", "refused_ok": "молчит"}[verdict]
        print(
            f"{case['id']:24} {marker:11} {decision.score:6.2f} {decision.margin:6.2f}  {decision.reason}"
        )


def corpus_from_base() -> dict:
    """Верхняя граница: каждый вопрос базы задан дословно."""
    cases = []
    for mode in ("bank_support", "pizza_guest"):
        for question, _ in base_items(mode):
            cases.append({
                "id": f"self-{len(cases):02d}",
                "mode": mode,
                "question": question,
                "expect": question,
            })
    return {"version": 0, "frozen": "self", "cases": cases}


def main() -> int:
    parser = argparse.ArgumentParser(description="Замер быстрого пути")
    parser.add_argument("--min-score", type=float, default=resolve.MIN_SCORE)
    parser.add_argument("--min-margin", type=float, default=resolve.MIN_MARGIN)
    parser.add_argument("--sweep", action="store_true", help="таблица по порогам")
    parser.add_argument("--self", action="store_true", help="вопросы самой базы")
    parser.add_argument("--corpus", default=str(CORPUS_PATH), help="файл корпуса")
    parser.add_argument("--json", type=str, default="", help="куда сохранить результат")
    args = parser.parse_args()

    corpus = corpus_from_base() if args.self else json.loads(
        Path(args.corpus).read_text(encoding="utf-8-sig")
    )
    print(f"корпус: {corpus['frozen']} | кейсов: {len(corpus['cases'])}")
    print(f"порог score >= {args.min_score}, зазор >= {args.min_margin}")
    print()

    rows, known = run(corpus, args.min_score, args.min_margin)

    problems = validate(rows, known)
    if problems:
        print("ОШИБКИ КОРПУСА:")
        for problem in problems:
            print("  -", problem)
        return 2

    if args.sweep:
        print(f"{'порог':>6} {'hit':>4} {'wrong':>6} {'miss':>5} {'молчит':>7} {'покрытие':>9} {'точность':>9}")
        for threshold, stats in sweep(
            lambda t: run(corpus, t, args.min_margin), [0.45, 0.5, 0.55, 0.6, 0.62, 0.65, 0.7, 0.75, 0.8, 0.9]
        ):
            print(
                f"{threshold:6.2f} {stats['hit']:4} {stats['wrong']:6} {stats['miss']:5} "
                f"{stats['refused_ok']:7} {stats['coverage']:9.0%} {stats['precision']:9.0%}"
            )
        return 0

    render(rows)
    stats = summarize(rows)

    print()
    print(f"всего кейсов:       {len(rows)}")
    print(f"отвечено верно:     {stats['hit']}")
    print(f"отвечено неверно:   {stats['confidently_wrong']}  <-- обязано быть 0")
    print(f"отказ (есть ответ): {stats['miss']}")
    print(f"молчит (нет ответа):{stats['refused_ok']}")
    print(f"покрытие:           {stats['coverage']:.0%} от вопросов, у которых ответ в базе есть")
    print(f"точность ответов:   {stats['precision']:.0%}")

    positives = stats["positives"]
    print(
        f"положительных строк: ответов {positives['answered']}, "
        f"вопросов с ответом {positives['answerable']}"
    )

    if stats["vacuity"]["precision"]:
        print("ВАКУУМ: ответов ноль — «ошибок нет» здесь ничего не доказывает")
    if stats["vacuity"]["coverage"]:
        print("ВАКУУМ: вопросов с ответом ноль — покрытие не измерено")

    control_hit, control_all = random_control(corpus)
    baseline = control_hit / control_all if control_all else 0.0
    print(
        f"контроль (случайная статья): {control_hit} из {control_all} = {baseline:.0%}"
        f"  <-- с этим сравнивается покрытие"
    )

    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "corpus": corpus["frozen"],
                    "min_score": args.min_score,
                    "min_margin": args.min_margin,
                    "summary": stats,
                    "cases": [
                        {"id": c["id"], "verdict": v, "score": round(d.score, 3), "reason": d.reason}
                        for c, d, v in rows
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nрезультат сохранен: {args.json}")

    return 1 if stats["confidently_wrong"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
