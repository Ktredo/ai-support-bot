"""Тесты разбора базы знаний: разделы, нарезка, домены режимов."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kb import (  # noqa: E402
    COMMON_DOMAIN,
    MODE_DOMAINS,
    domain_for_mode,
    load_chunks,
    parse_coverage,
    resolve_path,
    split_blocks,
    split_sections,
)

KB_PATH = ROOT / resolve_path()


class ModeToDomain(unittest.TestCase):
    def test_bank_mode_maps_to_bank(self):
        self.assertEqual(domain_for_mode("bank_support"), "bank")

    def test_all_pizza_modes_share_one_domain(self):
        for mode in ("pizza_guest", "pizza_delivery", "pizza_staff"):
            self.assertEqual(domain_for_mode(mode), "pizza")

    def test_unknown_or_empty_mode_means_no_filter(self):
        self.assertIsNone(domain_for_mode("нет_такого"))
        self.assertIsNone(domain_for_mode(None))
        self.assertIsNone(domain_for_mode(""))

    def test_every_known_mode_has_a_domain(self):
        """Новый режим без домена молча искал бы по всей базе."""
        import prompts

        missing = set(prompts.MODES) - set(MODE_DOMAINS)
        self.assertEqual(missing, set(), f"у режимов нет домена: {missing}")


class Sections(unittest.TestCase):
    def test_without_markers_everything_is_common(self):
        sections = split_sections("первый абзац\n\nвторой абзац")

        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0][0], COMMON_DOMAIN)

    def test_markers_split_domains(self):
        text = "# [bank]\n\nбанковский факт\n\n# [pizza]\n\nпиццерийный факт"
        sections = split_sections(text)

        self.assertEqual([domain for domain, _ in sections], ["bank", "pizza"])
        self.assertIn("банковский факт", sections[0][1])
        self.assertIn("пиццерийный факт", sections[1][1])

    def test_marker_line_does_not_leak_into_text(self):
        sections = split_sections("# [bank]\n\nфакт")

        self.assertNotIn("[bank]", sections[0][1])

    def test_preamble_before_first_marker_is_common(self):
        sections = split_sections("общий факт\n\n# [bank]\n\nбанковский факт")

        self.assertEqual(sections[0][0], COMMON_DOMAIN)
        self.assertIn("общий факт", sections[0][1])

    def test_empty_section_is_dropped(self):
        sections = split_sections("# [bank]\n\n\n\n# [pizza]\n\nпицца")

        self.assertEqual([domain for domain, _ in sections], ["pizza"])


class Blocks(unittest.TestCase):
    def test_short_block_is_dropped(self):
        self.assertEqual(split_blocks("слишком коротко"), [])

    def test_normal_block_is_kept_whole(self):
        block = "Ограничения накладывает ФССП. Снять арест можно после постановления пристава."

        self.assertEqual(split_blocks(block), [block])

    def test_long_block_is_split_by_sentences(self):
        block = " ".join(f"Предложение номер {i} про арест и взыскание." for i in range(60))
        chunks = split_blocks(block)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 900, "кусок слишком длинный для эмбеддинга")
            self.assertGreaterEqual(len(chunk), 50)

    def test_blocks_are_split_by_blank_line(self):
        text = (
            "Первый факт про арест, которого хватает по длине для чанка. "
            "\n\n"
            "Второй факт про взыскание, тоже достаточной длины для чанка."
        )
        chunks = split_blocks(text)

        self.assertEqual(len(chunks), 2)


class RealKnowledgeBase(unittest.TestCase):
    """Проверяет фактический файл базы знаний."""

    def setUp(self):
        self.items = load_chunks(str(KB_PATH))

    def test_base_is_parsed(self):
        self.assertGreater(len(self.items), 10)

    def test_both_domains_present(self):
        domains = {domain for domain, _ in self.items}

        self.assertIn("bank", domains)
        self.assertIn("pizza", domains)

    def test_domains_are_not_mixed(self):
        bank = " ".join(text for domain, text in self.items if domain == "bank").lower()
        pizza = " ".join(text for domain, text in self.items if domain == "pizza").lower()

        self.assertIn("фссп", bank)
        self.assertIn("пицц", pizza)
        self.assertNotIn("пицц", bank, "пиццерийный факт попал в банковский раздел")
        self.assertNotIn("фссп", pizza, "банковский факт попал в пиццерийный раздел")

    def test_unknown_domain_absent(self):
        self.assertEqual({domain for domain, _ in self.items} - {"bank", "pizza", COMMON_DOMAIN}, set())

    def test_missing_file_returns_empty(self):
        self.assertEqual(load_chunks(str(ROOT / "нет-такого-файла.txt")), [])


class ParseCoverage(unittest.TestCase):
    """Смена формата не должна проходить незамеченной."""

    def test_real_base_is_fully_parsed(self):
        parsed, unparsed = parse_coverage(load_chunks(str(KB_PATH)))

        self.assertGreater(parsed, 0)
        self.assertEqual(unparsed, 0, "в базе есть куски без пары ВОПРОС/ОТВЕТ")

    def test_changed_format_is_counted_as_unparsed(self):
        items = [
            ("bank", "ВОПРОС: Почему арест?\nОТВЕТ: Ограничения ставит ФССП."),
            ("bank", "Q: Почему арест?\nA: Ограничения ставит ФССП."),
        ]

        parsed, unparsed = parse_coverage(items)

        self.assertEqual((parsed, unparsed), (1, 1))

    def test_answer_without_question_is_unparsed(self):
        items = [("bank", "ОТВЕТ: просто ответ без вопроса")]

        self.assertEqual(parse_coverage(items), (0, 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
