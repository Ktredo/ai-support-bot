"""Тесты правил выбора шаблона: без модели, с правом отказа."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import templates  # noqa: E402
from selector import (  # noqa: E402
    MIN_ARTICLE_SCORE_PLAIN,
    MIN_ARTICLE_SCORE_TOPIC,
    select,
)
from tests.support import make_system  # noqa: E402

DOC_ANSWER = (
    "Подходящий документ можно отправить в электронном виде (PDF или скриншоты "
    "хорошего качества) или в бумажном (чёткое фото всех страниц)."
)
DOC_RECORD = (
    "Какой формат документов подходит для снятия ареста?",
    DOC_ANSWER,
    f"ВОПРОС: Какой формат документов подходит для снятия ареста?\nОТВЕТ: {DOC_ANSWER}",
)

DEBIT_ANSWER = "Банк обязан списать деньги, если пристав отправил документ о взыскании."
DEBIT_RECORD = (
    "Почему списали деньги? Как работает порядок взыскания?",
    DEBIT_ANSWER,
    f"ВОПРОС: Почему списали деньги?\nОТВЕТ: {DEBIT_ANSWER}",
)

PIZZA_ANSWER = "Да, «Маргарита» и «Четыре сыра» — отличные вегетарианские варианты."
PIZZA_RECORD = (
    "У вас есть пицца без мяса?",
    PIZZA_ANSWER,
    f"ВОПРОС: У вас есть пицца без мяса?\nОТВЕТ: {PIZZA_ANSWER}",
)

GROUNDED_ANSWER = "Ограничения накладывает ФССП."


class Selection(unittest.TestCase):
    def test_documents_intent_is_selected(self):
        selection = select(
            "какие документы нужно прислать чтобы снять арест",
            "bank_support",
            [DOC_RECORD, DEBIT_RECORD],
        )

        self.assertIsNotNone(selection)
        self.assertEqual(selection.template_id, "documents")
        self.assertEqual(selection.slots["document"], "фото всех страниц документа")
        self.assertIn("формат документов", selection.reason)

    def test_selected_template_renders(self):
        selection = select(
            "какие документы прислать", "bank_support", [DOC_RECORD, DEBIT_RECORD]
        )

        rendered = templates.render(
            selection.template_id, selection.slots, selection.context, "bank_support"
        )

        self.assertTrue(rendered.ok, rendered.reason)
        self.assertIn(DOC_ANSWER, rendered.text)

    def test_why_debited_intent_adds_empathy(self):
        selection = select(
            "ПОЧЕМУ СПИСАЛИ ВСЮ ЗАРПЛАТУ! ВЕРНИТЕ ДЕНЬГИ!",
            "bank_support",
            [DEBIT_RECORD, DOC_RECORD],
        )

        self.assertIsNotNone(selection)
        self.assertEqual(selection.template_id, "explain")
        self.assertTrue(selection.slots["empathy"].startswith("Я понимаю"))

    def test_calm_question_gets_no_empathy(self):
        selection = select(
            "почему списали деньги", "bank_support", [DEBIT_RECORD, DOC_RECORD]
        )

        self.assertIsNotNone(selection)
        self.assertEqual(selection.slots["empathy"], "")


class Refusals(unittest.TestCase):
    """Отказ — это фича: лучше промолчать, чем выбрать не тот шаблон."""

    def test_two_triggers_at_once_is_ambiguous(self):
        selection = select(
            "почему списали и какие документы нужны",
            "bank_support",
            [DOC_RECORD, DEBIT_RECORD],
        )

        self.assertIsNone(selection)

    def test_no_trigger_means_no_selection(self):
        self.assertIsNone(select("здравствуйте", "bank_support", [DOC_RECORD]))

    def test_weak_article_match_is_refused(self):
        unrelated = (
            "Когда откроется новый офис?",
            "Офис откроется в следующем квартале.",
            "ВОПРОС: Когда откроется новый офис?\nОТВЕТ: Офис откроется в следующем квартале.",
        )
        selection = select("какие документы прислать", "bank_support", [unrelated])

        self.assertIsNone(selection)

    def test_article_about_another_topic_is_refused(self):
        """Триггер про документы, а лучшая статья — не про документы."""
        wrong_topic = (
            "Что прислать в банк?",
            "Обратитесь в чат поддержки, мы поможем.",
            "ВОПРОС: Что прислать в банк?\nОТВЕТ: Обратитесь в чат поддержки.",
        )
        selection = select("что прислать", "bank_support", [wrong_topic])

        self.assertIsNone(selection)

    def test_pizza_trigger_is_refused_in_bank_mode(self):
        selection = select(
            "какую пиццу посоветуешь", "bank_support", [PIZZA_RECORD, DOC_RECORD]
        )

        self.assertIsNone(selection)

    def test_negative_article_is_not_chosen_for_a_positive_question(self):
        """Реальный случай: «почему списали» против «почему НЕ списываются».

        Раньше без полярности обе статьи были равны и правило отвечало не на тот
        вопрос. Теперь отрицание штрафуется, и выбирается верная статья.
        """
        negative_article = (
            "Почему деньги не списываются в счёт взыскания?",
            "На балансе могут быть деньги, не подлежащие взысканию. При аресте "
            "деньги только блокируются, списаний не будет.",
            "ВОПРОС: Почему деньги не списываются?\nОТВЕТ: При аресте деньги только блокируются.",
        )

        selection = select(
            "почему списали деньги", "bank_support", [negative_article, DEBIT_RECORD]
        )

        self.assertIsNotNone(selection)
        self.assertIn("Почему списали деньги", selection.reason)
        self.assertNotIn("не списываются", selection.reason)

    def test_two_equally_plausible_articles_are_refused(self):
        """Если статьи неотличимы по словам — отказ, а не монетка."""
        first = (
            "Почему списали деньги?",
            "Банк обязан списать деньги по документу.",
            "ВОПРОС: Почему списали деньги?\nОТВЕТ: Банк обязан списать деньги.",
        )
        second = (
            "Почему списали деньги",
            "Банк обязан списать деньги по документу пристава.",
            "ВОПРОС: Почему списали деньги\nОТВЕТ: Банк обязан списать по документу пристава.",
        )

        selection = select(
            "почему списали деньги", "bank_support", [first, second]
        )

        self.assertIsNone(selection, "неотличимые статьи должны приводить к отказу")

    def test_no_records_means_no_selection(self):
        self.assertIsNone(select("какие документы прислать", "bank_support", []))

    def test_empty_question_is_refused(self):
        self.assertIsNone(select("", "bank_support", [DOC_RECORD]))

    def test_handoff_is_never_selected_by_rules(self):
        """handoff — запасной шаблон, его выбирает не правило, а конвейер."""
        for question in ("передайте оператору", "соедините с человеком"):
            for record in (DOC_RECORD, DEBIT_RECORD, PIZZA_RECORD):
                selection = select(question, "bank_support", [record])
                self.assertNotEqual(
                    getattr(selection, "template_id", None), "handoff"
                )


class PizzaSelection(unittest.TestCase):
    SHARP = (
        "Какие у вас есть острые пиццы?",
        "Самая острая — «Диабло» (бекон, пепперони, острый перец, соус спайси).",
        "ВОПРОС: Какие у вас есть острые пиццы?\nОТВЕТ: Самая острая — «Диабло».",
    )

    def test_pizza_is_taken_from_the_article(self):
        selection = select("какую пиццу посоветуешь", "pizza_guest", [PIZZA_RECORD])

        self.assertIsNotNone(selection)
        self.assertEqual(selection.template_id, "pizza_offer")
        self.assertEqual(selection.slots["pizza"], "«Маргарита»")

    def test_pizza_named_in_question_wins(self):
        selection = select(
            "какую пиццу посоветуешь, хочу диабло", "pizza_guest", [self.SHARP]
        )

        self.assertIsNotNone(selection)
        self.assertEqual(selection.slots["pizza"], "«Диабло»")


class Thresholds(unittest.TestCase):
    def test_thresholds_are_sane(self):
        self.assertGreater(MIN_ARTICLE_SCORE_TOPIC, 0)
        self.assertGreater(MIN_ARTICLE_SCORE_PLAIN, MIN_ARTICLE_SCORE_TOPIC)

    def test_all_templates_with_triggers_have_domains(self):
        for template in templates.TEMPLATES:
            if template.triggers:
                self.assertTrue(template.domains, template.id)


class PipelineUsesTemplates(unittest.TestCase):
    """Шаблонный путь обязан обходиться без модели."""

    def test_template_answer_without_model(self):
        system = make_system(
            answer=GROUNDED_ANSWER, qa=[("Какой формат документов подходит для снятия ареста?", DOC_ANSWER)]
        )

        _, client_answer, note = system.process_query(
            "u1", "bank_support", "какие документы нужно прислать", "Нет данных"
        )

        self.assertIn(DOC_ANSWER, client_answer)
        self.assertEqual(system._ask_llm.prompts, [], "модель не должна вызываться")
        self.assertIn("шаблон", note.lower())

    def test_unmatched_question_goes_to_model(self):
        system = make_system(answer=GROUNDED_ANSWER, qa=[("Почему списали деньги?", DEBIT_ANSWER)])

        system.process_query("u2", "bank_support", "подскажите пожалуйста", "Нет данных")

        self.assertNotEqual(system._ask_llm.prompts, [])

    def test_template_answer_goes_to_memory(self):
        system = make_system(answer=GROUNDED_ANSWER, qa=[("Почему списали деньги?", DEBIT_ANSWER)])

        system.process_query("u3", "bank_support", "почему списали деньги", "Нет данных")

        history = " ".join(system.get_memory("u3"))
        self.assertIn("списать деньги", history)


if __name__ == "__main__":
    unittest.main(verbosity=2)
