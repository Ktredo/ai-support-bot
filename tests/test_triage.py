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
    check_rewrite,
    content_words,
    retention,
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
        """Шумовые слова («ало», ругательства) тоже считаются значимыми.

        Проверка от этого консервативнее: длинное эмоциональное сообщение чаще
        откатывается к исходному вопросу. Это осознанный выбор — потерять
        переформулировку дешевле, чем уехать не туда.
        """
        rewrite = "как вернуть списанные деньги с зарплаты"

        clean, _ = check_rewrite(
            "Почему у меня списали всю зарплату?", rewrite, "bank_support"
        )
        noisy, _ = check_rewrite(
            "АЛО ЕБЛАНЫ, ПОЧЕМУ У МЕНЯ СПИСАЛИ ВСЮ ЗАРПЛАТУ?", rewrite, "bank_support"
        )

        self.assertTrue(clean, "корректная переформулировка без шума должна проходить")
        self.assertFalse(noisy, "с эмоциональным шумом — откат к исходному вопросу")

    def test_faithful_bank_rewrite_is_accepted(self):
        question = "Сколько ждать снятия ареста от ФНС?"
        query = "сроки снятия ареста фнс"

        trusted, kept = check_rewrite(question, query, "bank_support")

        self.assertTrue(trusted)
        self.assertGreaterEqual(kept, MIN_RETENTION)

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
            triage="ЗАПРОС: сроки снятия ареста фнс",
        )

        search_query, _, _ = system.process_query(
            "u2", "bank_support", "Сколько ждать снятия ареста от ФНС?", "Нет данных"
        )

        self.assertEqual(search_query, "сроки снятия ареста фнс")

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
