"""Тесты метаданных индекса: когда переиндексировать базу знаний.

Чистые функции, без Qdrant и без эмбеддингов — запускаются на stdlib:

    py -3.12 -m unittest tests.test_index_meta -v
"""
import contextlib
import shutil
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from index_meta import (  # noqa: E402
    needs_reindex,
    chunks_fingerprint,
    point_id,
    read_meta,
    write_meta,
)

MODEL = "intfloat/multilingual-e5-small"
SIZE = 384
CHUNKS = [("bank", "первый факт про арест"), ("bank", "второй факт про взыскание")]


@contextlib.contextmanager
def _temp_dir():
    """Контекстный менеджер с временным каталогом, доступным для записи.

    `tempfile` не используем намеренно: он создает каталог с mode=0o700, а в
    некоторых окружениях (песочница, ограниченный токен) такой каталог потом
    недоступен процессу на запись. Здесь каталог создается обычным mkdir.
    """
    last_error: OSError | None = None
    path = None
    for base in (Path(tempfile.gettempdir()), ROOT / ".tmp"):
        try:
            base.mkdir(parents=True, exist_ok=True)
            path = base / f"index-meta-{uuid.uuid4().hex[:10]}"
            path.mkdir()
            probe = path / ".write_probe"
            probe.write_text("x", encoding="utf-8")
            probe.unlink()
        except OSError as exc:
            last_error = exc
            if path is not None:
                shutil.rmtree(path, ignore_errors=True)
                path = None
            continue
        break

    if path is None:
        raise RuntimeError(f"нет каталога, доступного для записи: {last_error}")

    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


class Fingerprint(unittest.TestCase):
    def test_same_chunks_same_fingerprint(self):
        self.assertEqual(
            chunks_fingerprint(CHUNKS, MODEL, SIZE),
            chunks_fingerprint(list(CHUNKS), MODEL, SIZE),
        )

    def test_changed_chunk_changes_fingerprint(self):
        changed = [CHUNKS[0], ("bank", "совсем другой факт")]
        self.assertNotEqual(
            chunks_fingerprint(CHUNKS, MODEL, SIZE),
            chunks_fingerprint(changed, MODEL, SIZE),
        )

    def test_order_matters(self):
        self.assertNotEqual(
            chunks_fingerprint(CHUNKS, MODEL, SIZE),
            chunks_fingerprint(list(reversed(CHUNKS)), MODEL, SIZE),
        )

    def test_model_and_size_are_part_of_fingerprint(self):
        base = chunks_fingerprint(CHUNKS, MODEL, SIZE)
        self.assertNotEqual(base, chunks_fingerprint(CHUNKS, "другая-модель", SIZE))
        self.assertNotEqual(base, chunks_fingerprint(CHUNKS, MODEL, 768))
        self.assertNotEqual(base, chunks_fingerprint(CHUNKS, MODEL, SIZE, version=99))

    def test_added_chunk_changes_fingerprint(self):
        self.assertNotEqual(
            chunks_fingerprint(CHUNKS, MODEL, SIZE),
            chunks_fingerprint(CHUNKS + [("bank", "третий")], MODEL, SIZE),
        )

    def test_domain_is_part_of_fingerprint(self):
        """Перенос куска в другой раздел тоже требует пересборки индекса."""
        moved = [("pizza", "первый факт про арест"), CHUNKS[1]]
        self.assertNotEqual(
            chunks_fingerprint(CHUNKS, MODEL, SIZE),
            chunks_fingerprint(moved, MODEL, SIZE),
        )


class PointId(unittest.TestCase):
    def test_is_deterministic_and_valid_uuid(self):
        first = point_id("один и тот же текст")
        second = point_id("один и тот же текст")

        self.assertEqual(first, second)
        self.assertEqual(str(uuid.UUID(first)), first)

    def test_different_chunks_get_different_ids(self):
        self.assertNotEqual(point_id("первый"), point_id("второй"))

    def test_duplicate_chunks_collapse_to_one_id(self):
        """Одинаковые куски не должны дублироваться в коллекции."""
        self.assertEqual(point_id("факт"), point_id("факт"))


class ReindexDecision(unittest.TestCase):
    def setUp(self):
        self.fingerprint = chunks_fingerprint(CHUNKS, MODEL, SIZE)
        self.meta = {"fingerprint": self.fingerprint, "model": MODEL, "chunks": len(CHUNKS)}

    def test_empty_knowledge_base_is_not_indexed(self):
        need, reason = needs_reindex({}, self.fingerprint, 0, 0)

        self.assertFalse(need)
        self.assertIn("пуста", reason)

    def test_missing_meta_forces_reindex(self):
        need, reason = needs_reindex({}, self.fingerprint, len(CHUNKS), len(CHUNKS))

        self.assertTrue(need)
        self.assertIn("метаданных", reason)

    def test_fresh_index_is_skipped(self):
        need, reason = needs_reindex(self.meta, self.fingerprint, len(CHUNKS), len(CHUNKS))

        self.assertFalse(need)
        self.assertIn("актуален", reason)

    def test_edited_knowledge_base_forces_reindex(self):
        new_fingerprint = chunks_fingerprint(CHUNKS + [("bank", "новый факт")], MODEL, SIZE)
        need, reason = needs_reindex(self.meta, new_fingerprint, len(CHUNKS), len(CHUNKS) + 1)

        self.assertTrue(need)
        self.assertIn("изменилась", reason)

    def test_point_count_mismatch_forces_reindex(self):
        """Коллекцию почистили руками — восстанавливаем, а не радуемся отпечатку."""
        need, reason = needs_reindex(self.meta, self.fingerprint, 1, len(CHUNKS))

        self.assertTrue(need)
        self.assertIn("векторов", reason)


class MetaFile(unittest.TestCase):
    def test_roundtrip(self):
        with _temp_dir() as tmp:
            meta = {"fingerprint": "abc", "chunks": 3}
            write_meta(tmp, meta)

            self.assertEqual(read_meta(tmp), meta)

    def test_missing_file_returns_empty_dict(self):
        with _temp_dir() as tmp:
            self.assertEqual(read_meta(Path(tmp) / "нет-такого"), {})

    def test_corrupted_file_returns_empty_dict(self):
        with _temp_dir() as tmp:
            path = Path(tmp) / "index_meta.json"
            path.write_text("{битый json", encoding="utf-8")

            self.assertEqual(read_meta(tmp), {})

    def test_write_creates_directory(self):
        with _temp_dir() as tmp:
            target = Path(tmp) / "qdrant_db"
            write_meta(target, {"fingerprint": "x"})

            self.assertTrue((target / "index_meta.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
