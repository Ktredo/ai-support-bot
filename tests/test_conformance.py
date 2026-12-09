"""Контроль корпусов: ожидания должны существовать в базе.

Если база изменится, а корпус нет — замер молча станет бессмысленным.
Этот тест падает первым.
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import kb  # noqa: E402
import prompts  # noqa: E402

CORPORA = {
    "easy": ROOT / "conformance" / "fastpath.json",
    "hard": ROOT / "conformance" / "fastpath_hard.json",
}


def load_corpus(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def questions_by_mode() -> dict[str, set[str]]:
    by_mode: dict[str, set[str]] = {}
    for domain, text in kb.load_chunks(str(ROOT / "knowledge_base.txt")):
        qa = kb.parse_qa(text)
        if not qa:
            continue
        for mode, mode_domain in kb.MODE_DOMAINS.items():
            if mode_domain == domain:
                by_mode.setdefault(mode, set()).add(qa[0])
    return by_mode


class CorporaAreConsistentWithTheBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpora = {name: load_corpus(path) for name, path in CORPORA.items()}
        cls.known = questions_by_mode()

    def test_corpora_are_not_empty(self):
        for name, corpus in self.corpora.items():
            self.assertGreater(len(corpus["cases"]), 5, name)

    def test_ids_are_unique_within_a_corpus(self):
        for name, corpus in self.corpora.items():
            ids = [case["id"] for case in corpus["cases"]]
            self.assertEqual(len(ids), len(set(ids)), name)

    def test_modes_exist(self):
        for name, corpus in self.corpora.items():
            for case in corpus["cases"]:
                self.assertIn(case["mode"], prompts.MODES, f"{name}:{case['id']}")

    def test_expected_article_exists_in_the_base(self):
        for name, corpus in self.corpora.items():
            for case in corpus["cases"]:
                expect = case["expect"]
                if expect is None:
                    continue
                with self.subTest(corpus=name, case=case["id"]):
                    self.assertIn(
                        expect,
                        self.known.get(case["mode"], set()),
                        f"{name}:{case['id']} ждет статью, которой нет в базе",
                    )

    def test_both_corpora_contain_unanswerable_cases(self):
        """В каждом корпусе должна быть проверка на молчание."""
        for name, corpus in self.corpora.items():
            silent = [case for case in corpus["cases"] if case["expect"] is None]
            self.assertGreater(len(silent), 0, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
