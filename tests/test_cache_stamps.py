"""Кэш по статье: правка одной статьи не должна ронять чужие записи.

Идея взята из PANTHEON S14 (частичная инвалидация по клаузам): меняется только
то, что действительно изменилось. Раньше ключ кэша включал версию всего файла,
и любая правка выкидывала все 27 статей.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cache import AnswerCache  # noqa: E402
from tests.support import ensure_importable, make_system  # noqa: E402

ensure_importable()
from main import _digest  # noqa: E402

QA = [
    ("Почему арест?", "арест наложен судом"),
    ("Как вернуть перевод?", "вернуть через заявление"),
]


class ArticleStamps(unittest.TestCase):
    def setUp(self):
        self.system = make_system(answer="модельный ответ", qa=list(QA))
        self.system.cache = AnswerCache()
        self.stamp = ("article", "bank_support", "Почему арест?", _digest("арест наложен судом"))

    def test_stamp_valid_while_article_unchanged(self):
        self.assertTrue(self.system._stamp_ok(self.stamp))

    def test_edit_of_another_article_keeps_stamp(self):
        """Поменяли соседнюю статью — эта запись остаётся годной."""
        self.system.rag.qa = [
            ("Почему арест?", "арест наложен судом"),
            ("Как вернуть перевод?", "вернуть через заявление и паспорт"),
        ]

        self.assertTrue(self.system._stamp_ok(self.stamp))

    def test_edit_of_the_article_kills_the_stamp(self):
        self.system.rag.qa = [
            ("Почему арест?", "арест наложен судом и приставами"),
            ("Как вернуть перевод?", "вернуть через заявление"),
        ]

        self.assertFalse(self.system._stamp_ok(self.stamp))

    def test_kb_stamp_dies_on_version_change(self):
        stamp = ("kb", self.system.rag.version)

        self.assertTrue(self.system._stamp_ok(stamp))
        self.system.rag.version = "version-2"
        self.assertFalse(self.system._stamp_ok(stamp))

    def test_unknown_stamp_kind_is_refused(self):
        self.assertFalse(self.system._stamp_ok(("something-else",)))


class CacheCheck(unittest.TestCase):
    def test_stale_entry_is_dropped(self):
        store = AnswerCache()
        store.put("k", ("q", "a", "n"), stamp=("kb", "v1"))

        self.assertIsNone(store.get("k", check=lambda stamp: False))
        self.assertIsNone(store.get("k"), "просроченная запись должна быть удалена")

    def test_fresh_entry_is_returned(self):
        store = AnswerCache()
        store.put("k", ("q", "a", "n"), stamp=("kb", "v1"))

        self.assertEqual(
            store.get("k", check=lambda stamp: stamp == ("kb", "v1")),
            ("q", "a", "n"),
        )


class PipelineCache(unittest.TestCase):
    def test_answer_from_fast_path_is_cached(self):
        system = make_system(answer="модельный ответ", qa=list(QA))
        system.cache = AnswerCache()

        first = system.process_query("u1", "bank_support", "Почему арест?", "Нет данных")
        second = system.process_query("u2", "bank_support", "Почему арест?", "Нет данных")

        self.assertEqual(first, second)
        self.assertEqual(len(system.cache), 1)

    def test_changed_article_is_recomputed(self):
        system = make_system(answer="модельный ответ", qa=list(QA))
        system.cache = AnswerCache()

        system.process_query("u1", "bank_support", "Почему арест?", "Нет данных")
        system.rag.qa = [
            ("Почему арест?", "арест наложен судом и приставами"),
            ("Как вернуть перевод?", "вернуть через заявление"),
        ]

        _, answer, _ = system.process_query("u2", "bank_support", "Почему арест?", "Нет данных")

        self.assertIn("приставами", answer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
