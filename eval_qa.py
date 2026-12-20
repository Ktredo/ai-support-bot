# eval_qa.py
"""Одна команда: прогнать все проверки и напечатать QA-сводку.

Запускает гейты по очереди, печатает PASS/FAIL и ключевое число каждого.
Код возврата 1, если хоть один гейт упал.

Запуск:

    py -3.12 eval_qa.py
    py -3.12 eval_qa.py --json qa_report.json
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

# Тесты, которым нужен pytest (fastapi/requests подставляются в conftest).
PYTEST_ONLY = {"test_api", "test_textutils"}


def run(args: list[str], timeout: int = 300):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    try:
        result = subprocess.run(
            args, cwd=str(ROOT), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
        return result.returncode, (result.stdout or "") + (result.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "таймаут"


def tests_command() -> tuple[list[str], str]:
    """pytest, если он есть; иначе unittest по всем stdlib-модулям."""
    try:
        import pytest  # noqa: F401
        return [PY, "-m", "pytest", "-q"], "pytest"
    except ImportError:
        modules = [
            f"tests.{path.stem}"
            for path in sorted((ROOT / "tests").glob("test_*.py"))
            if path.stem not in PYTEST_ONLY
        ]
        return [PY, "-m", "unittest", *modules], "unittest (без pytest)"


def describe(name: str, output: str) -> str:
    """Достать из вывода ключевое число для сводки."""
    if name == "тесты":
        match = re.search(r"Ran (\d+) tests", output)
        return f"{match.group(1)} тестов" if match else ""

    if name.startswith("быстрый путь"):
        wrong = re.search(r"отвечено неверно:\s+(\d+)", output)
        coverage = re.search(r"покрытие:\s+(\d+)%", output)
        parts = []
        if coverage:
            parts.append(f"покрытие {coverage.group(1)}%")
        if wrong:
            parts.append(f"неверных {wrong.group(1)}")
        if "ВАКУУМ" in output:
            parts.append("вакуум")
        return ", ".join(parts)

    if name == "метаморфные инварианты":
        match = re.search(r"итого\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", output)
        return f"нарушений {match.group(4)} из {match.group(1)}" if match else ""

    if name == "детектор инъекций":
        recall = re.search(r"полнота \(recall\):\s+(\d+)%", output)
        false = re.search(r"ложных на нормальных:\s+(\d+) из (\d+)", output)
        parts = []
        if recall:
            parts.append(f"полнота {recall.group(1)}%")
        if false:
            parts.append(f"ложных {false.group(1)}/{false.group(2)}")
        return ", ".join(parts)

    if name == "политики эскалации":
        safe = re.search(r"\b300 safe\s+\S+\s+\S+\s+(\d+)%\s+(\S+)\s+(\S+)", output)
        return f"safe: неверных {safe.group(1)}%" if safe else ""

    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="QA-сводка по всем гейтам")
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    tests_cmd, runner = tests_command()
    checks = [
        ("тесты", tests_cmd),
        ("быстрый путь: лёгкий корпус", [PY, "eval_fastpath.py"]),
        ("быстрый путь: вопросы базы", [PY, "eval_fastpath.py", "--self"]),
        ("быстрый путь: трудный корпус", [PY, "eval_fastpath.py", "--corpus", "conformance/fastpath_hard.json"]),
        ("метаморфные инварианты", [PY, "eval_metamorph.py"]),
        ("детектор инъекций", [PY, "eval_injection.py"]),
        ("политики эскалации", [PY, "eval_escalation.py", "--seeds", "5"]),
    ]

    print(f"QA-сводка | тесты: {runner}")
    print(f"{'гейт':30} {'итог':5} подробности")
    print("-" * 70)

    results = []
    failed = 0
    for name, command in checks:
        code, output = run(command)
        ok = code == 0
        failed += 0 if ok else 1
        results.append({"check": name, "passed": ok, "detail": describe(name, output)})
        print(f"{name:30} {'PASS' if ok else 'FAIL':5} {describe(name, output)}")
        if not ok:
            tail = [line for line in output.splitlines() if line.strip()][-4:]
            for line in tail:
                print(f"{'':30}   {line[:100]}")

    print("-" * 70)
    print(f"итог: {len(checks) - failed} из {len(checks)} гейтов пройдено")

    if args.json:
        Path(args.json).write_text(
            json.dumps({"checks": results, "passed": len(checks) - failed}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"отчёт: {args.json}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
