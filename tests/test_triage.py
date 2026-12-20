"""Тесты проверки переформулировки вопроса (triage).

Проверка детерминированная и не требует модели: сравниваем значимые слова
вопроса и запроса, который вернул триаж.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage import (  # noqa: E402
    MIN_RETENTION,
    UNVALIDATED_MODES,
    build_idf,
    check_rewrite,
    content_words,
    retention,
    stems,
    word_swap,
)
from tests.support import make_system  # noqa: E402

GROUNDED_ANSWER = (
    "Ограничения накладывает ФССП. Снять арест можно после постановления пристава."
)


class ContentWords(unittest.TestCase):
    def test_drops_service_words(self):
        words = content_words("И как мне быть, если у меня арест на зарплату?")

        self.assertEqual(words, {"арест", "зарплату"})

    def test_lowercases_and_strips_punctuation(self):
        self.assertEqual(content_words("АРЕСТ, СЧЁТ!"), {"арест", "счёт"})

    def test_drops_single_letters(self):
        self.assertNotIn("я", content_words("я и ты"))

    def test_empty_text(self):
        self.assertEqual(content_words(""), set())
        self.assertEqual(content_words(None), set())


class Retention(unittest.TestCase):
    def test_identical_text_keeps_everything(self):
        self.assertEqual(retention("Почему арест?", "Почему арест?"), 1.0)

    def test_word_forms_count_as_kept(self):
        """«списывать» и «списание» — одно слово после грубого стемминга."""
        score = retention("списывать зарплату", "списание зарплаты")

        self.assertEqual(score, 1.0)

    def test_lost_words_lower_the_score(self):
        score = retention("права списывать зарплату", "списание")

        self.assertLess(score, 0.5)

    def test_question_without_facts_is_not_penalized(self):
        self.assertEqual(retention("А что это?", "что-то"), 1.0)


class RewriteCheck(unittest.TestCase):
    def test_real_failure_from_logs_is_rejected(self):
        """Реальный случай: «не имеете права списывать» → «как отметить списание»."""
        question = "Вы не имеете права списывать всю зарплату, самый уебищный банк!"
        query = "как отметить списание зарплаты с карты"

        trusted, kept = check_rewrite(question, query, "bank_support")

        self.assertFalse(trusted, "потерянный смысл должен откатываться к исходному вопросу")
        self.assertLess(kept, MIN_RETENTION)

    def test_emotional_noise_lowers_retention(self):
        """Шумовые слова («ало», ругательства) тоже считаются значимыми."""
        rewrite = "как вернуть списанные деньги с зарплаты"

        clean = retention("Почему у меня списали всю зарплату?", rewrite)
        noisy = retention("АЛО ЕБЛАНЫ, ПОЧЕМУ У МЕНЯ СПИСАЛИ ВСЮ ЗАРПЛАТУ?", rewrite)

        self.assertLess(noisy, clean)

    def test_synonym_compression_now_falls_back(self):
        """Правило подмены строже: «сколько/ждать» → «сроки» — это замена.

        Цена честная: полезная переформулировка откатывается к исходному
        вопросу. Откат безопасен, неверный поиск — нет.
        """
        trusted, kept = check_rewrite(
            "Сколько ждать снятия ареста от ФНС?", "сроки снятия ареста фнс", "bank_support"
        )

        self.assertFalse(trusted)
        self.assertGreaterEqual(kept, MIN_RETENTION)

    def test_pure_compression_without_negation_is_accepted(self):
        question = "Почему списали деньги с карты?"
        query = "Почему списали деньги?"

        trusted, _ = check_rewrite(question, query, "bank_support")

        self.assertTrue(trusted, "запрос только выбрасывает слова — это допустимо")

    def test_dropping_negation_falls_back(self):
        """Сжатие выбросило «нет» — отрицание изменилось, откат к исходнику."""
        question = "Почему в Ozon Банке арест, а в других нет?"
        query = "арест в других банках"

        trusted, _ = check_rewrite(question, query, "bank_support")

        self.assertFalse(trusted)

    def test_adding_clarification_without_loss_is_accepted(self):
        question = "Почему списали деньги"
        query = "почему списали деньги со счёта"

        trusted, _ = check_rewrite(question, query, "bank_support")

        self.assertTrue(trusted)

    def test_pizza_expansion_is_not_validated(self):
        """В гостевом режиме переформулировка по эмоции — задуманное поведение."""
        question = "Хочу пиццу чтобы побеждать в доте"
        query = "сытная пицца для геймера"

        self.assertLess(retention(question, query), MIN_RETENTION)
        trusted, _ = check_rewrite(question, query, "pizza_guest")
        self.assertTrue(trusted)

    def test_staff_mode_is_validated(self):
        """А официанту нужны точные сущности, там проверка работает."""
        question = "В какой пицце есть глютен и лактоза?"
        query = "меню"

        trusted, _ = check_rewrite(question, query, "pizza_staff")

        self.assertFalse(trusted)

    def test_empty_query_is_rejected(self):
        trusted, _ = check_rewrite("Почему арест?", "   ", "bank_support")

        self.assertFalse(trusted)

    def test_all_modes_without_domain_are_validated(self):
        """Только два режима исключены, остальные проверяются."""
        self.assertEqual(UNVALIDATED_MODES, {"pizza_guest", "pizza_delivery"})


class Swaps(unittest.TestCase):
    """Подмена слова — не сжатие, и её надо отличать."""

    def test_verb_substitution_is_a_swap(self):
        problem = word_swap("Почему списали зарплату?", "Почему я получила зарплату?")

        self.assertIn("спис", problem)
        self.assertIn("полу", problem)

    def test_pure_compression_is_not_a_swap(self):
        self.assertEqual(word_swap("Почему в Ozon Банке арест, а", "арест в банках"), "")

    def test_pure_addition_is_not_a_swap(self):
        self.assertEqual(word_swap("Почему арест?", "почему арест на счёте"), "")

    def test_substitution_of_the_main_verb_is_rejected(self):
        """Реальный случай с локальной модели: «списали» → «получила»."""
        trusted, _ = check_rewrite(
            "ПОЧЕМУ У МЕНЯ СПИСАЛИ ВСЮ ЗАРПЛАТУ?",
            "Почему я получила всю зарплату?",
            "bank_support",
        )

        self.assertFalse(trusted)


class Idf(unittest.TestCase):
    CORPUS = ["списали деньги", "списали деньги", "списали зарплату", "арест счёта"]

    def test_rare_words_weigh_more(self):
        idf = build_idf(self.CORPUS)

        self.assertGreater(idf["арес"], idf["спис"])

    def test_losing_a_rare_word_costs_more(self):
        idf = build_idf(self.CORPUS)
        question = "списали арест"

        lost_rare = retention(question, "списали", idf)
        lost_common = retention(question, "арест", idf)

        self.assertLess(lost_rare, lost_common)

    def test_empty_corpus_means_no_weighting(self):
        self.assertEqual(build_idf([]), {})
        self.assertAlmostEqual(retention("арест счёт", "арест"), 0.5)

    def test_stems_are_four_letters(self):
        self.assertEqual(stems("Почему арест?"), {"поче", "арес"})


class PipelineUsesOriginalQuestion(unittest.TestCase):
    def test_bad_rewrite_falls_back_to_client_question(self):
        system = make_system(
            answer=GROUNDED_ANSWER,
            triage="ЗАПРОС: как отметить списание зарплаты с карты",
        )

        search_query, _, _ = system.process_query(
            "u1", "bank_support", "Вы не имеете права списывать всю зарплату", "Нет данных"
        )

        self.assertEqual(search_query, "Вы не имеете права списывать всю зарплату")

    def test_good_rewrite_is_used(self):
        system = make_system(
            answer=GROUNDED_ANSWER,
            triage="ЗАПРОС: Сколько дней нужно ждать для снятия ареста от ФНС?",
        )

        search_query, _, _ = system.process_query(
            "u2", "bank_support", "Сколько ждать снятия ареста от ФНС?", "Нет данных"
        )

        self.assertEqual(search_query, "Сколько дней нужно ждать для снятия ареста от ФНС?")

    def test_retrieval_receives_the_search_query(self):
        """В поиск должен уйти именно тот запрос, который вернул пайплайн."""
        system = make_system(answer=GROUNDED_ANSWER, triage="ЗАПРОС: меню")

        search_query, _, _ = system.process_query(
            "u3", "pizza_guest", "Хочу пиццу чтобы побеждать в доте", "Нет данных"
        )

        self.assertEqual(system.rag.queries[0][0], search_query)

    def test_mode_is_passed_to_retrieval(self):
        system = make_system(answer=GROUNDED_ANSWER)

        system.process_query("u4", "bank_support", "Почему арест?", "Нет данных")

        self.assertEqual(system.rag.queries[0][1], "bank_support")


if __name__ == "__main__":
    unittest.main(verbosity=2)
