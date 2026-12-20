# templates.py
"""Шаблоны ответа: текст клиенту собирает код, а не модель.

Свойство, которое здесь обеспечивается: **ни один байт ответа клиенту не
приходит из свободного текста модели**. Модель (в будущем) выбирает шаблон и
заполняет слоты; шаблон и слоты проверяются детерминированно, значения
фактических слотов берутся из базы дословно, рендер делает `str.format`.

Отсюда два следствия:

* инъекция в ответ невозможна — рендер не содержит свободного текста;
* выбор шаблона можно проверять без ответа: `audit_payload` отдаёт вопрос,
  шаблон, интент и имена слотов, а значений там нет — отравленное значение не
  влияет на проверку выбора. В текущем пайплайне модельный аудитор на пути
  шаблона не вызывается: ответ собран кодом, слоты проверены `validate_slot`.
  Модельный аудитор (`auditor.FactAuditor`) вызывается только на пути
  генерации и видит готовый ответ вместе с контекстом и вопросом.
"""
from dataclasses import dataclass, field

import kb
import safety
from injection import looks_like_injection

# Виды слотов. Свободного текста нет ни в одном: всё либо из списка, либо
# число, либо дата, либо дословная цитата из базы.
ENUM = "enum"
NUMBER = "number"
DATE = "date"
LITERAL = "literal"

MAX_LITERAL_LEN = 300
MAX_ANSWER_LEN = 700


@dataclass(frozen=True)
class Slot:
    kind: str
    values: tuple[str, ...] = ()
    required: bool = True


@dataclass(frozen=True)
class Template:
    id: str
    intent: str
    domains: tuple[str, ...]
    text: str
    slots: dict[str, Slot] = field(default_factory=dict)
    # Фразы в вопросе клиента, по которым правило выбирает этот шаблон.
    triggers: tuple[str, ...] = ()
    # Слова, которые обязаны быть в статье базы: защита от «похожей, но не той».
    topic_words: tuple[str, ...] = ()

    def slot_names(self) -> tuple[str, ...]:
        return tuple(self.slots)


# Реестр. Шаблоны пишутся людьми, проверяются тестами и не генерируются.
TEMPLATES: tuple[Template, ...] = (
    Template(
        id="explain",
        intent="объяснить правило из базы",
        domains=("bank", "pizza"),
        text="{empathy}{fact}",
        slots={
            "empathy": Slot(ENUM, ("", "Я понимаю ваше негодование. ", "Мне жаль, что так вышло. ")),
            "fact": Slot(LITERAL),
        },
        triggers=(
            "почему списали",
            "почему арест",
            "почему ограничили",
            "за что списали",
            "почему удержали",
        ),
    ),
    Template(
        id="documents",
        intent="какие документы подойдут",
        domains=("bank",),
        text="{empathy}Подойдёт {document}. {fact}",
        slots={
            "empathy": Slot(ENUM, ("", "Я понимаю ваше негодование. ")),
            "document": Slot(
                ENUM,
                (
                    "выписка с «Госуслуг»",
                    "постановление пристава о снятии",
                    "фото всех страниц документа",
                ),
            ),
            "fact": Slot(LITERAL),
        },
        triggers=(
            "какие документы",
            "какой документ",
            "что прислать",
            "что подойдет",
            "формат документ",
        ),
        topic_words=("документ", "формат", "фото", "скриншот", "pdf", "госуслуг"),
    ),
    Template(
        id="pizza_offer",
        intent="предложить пиццу из меню",
        domains=("pizza",),
        text="Из меню подойдёт {pizza}. {fact}",
        slots={
            "pizza": Slot(ENUM, ("«Диабло»", "«Маргарита»", "«Деревенская»", "«Четыре сыра»")),
            "fact": Slot(LITERAL),
        },
        triggers=(
            "какую пиццу",
            "что посоветуешь",
            "посоветуй пиццу",
            "что взять",
            "острые пицц",
            "пицца без мяса",
        ),
        topic_words=("пицц",),
    ),
    Template(
        id="handoff",
        intent="передать оператору",
        domains=("bank", "pizza"),
        text="Я уточню информацию и вернусь с ответом.",
        slots={},
    ),
)

BY_ID: dict[str, Template] = {template.id: template for template in TEMPLATES}


@dataclass(frozen=True)
class Rendered:
    """Результат сборки ответа: либо текст, либо причина отказа."""

    text: str | None
    template_id: str
    slots_used: tuple[str, ...]
    reason: str

    @property
    def ok(self) -> bool:
        return self.text is not None


def get(template_id: str) -> Template | None:
    return BY_ID.get(template_id)


def allowed_for(mode: str | None) -> tuple[Template, ...]:
    """Шаблоны, разрешённые в домене режима."""
    domain = kb.domain_for_mode(mode)
    if not domain:
        return ()
    return tuple(template for template in TEMPLATES if domain in template.domains)


def validate_slot(name: str, slot: Slot, value: str, context: str) -> str | None:
    """Проверяет одно значение слота. Возвращает причину отказа или None."""
    if not isinstance(value, str):
        return f"слот {name}: значение должно быть строкой"

    value = value.strip()

    if slot.kind == ENUM:
        if value not in {allowed.strip() for allowed in slot.values}:
            return f"слот {name}: значение не из списка"
        return None

    if slot.kind == NUMBER:
        digits = value.replace(" ", "").replace(",", ".")
        if not digits.replace(".", "", 1).isdigit():
            return f"слот {name}: не число"
        return None

    if slot.kind == DATE:
        parts = value.replace("-", ".").replace("/", ".").split(".")
        if len(parts) != 3 or not all(part.isdigit() for part in parts):
            return f"слот {name}: не дата (ожидается ДД.ММ.ГГГГ)"
        return None

    if slot.kind == LITERAL:
        # Ключевая проверка: фактический слот обязан быть подстрокой найденного
        # куска базы. Уговорить это нельзя — сравнение точное.
        if not value:
            return f"слот {name}: пустое значение"
        if len(value) > MAX_LITERAL_LEN:
            return f"слот {name}: длиннее {MAX_LITERAL_LEN} символов"
        # Пробелы нормализуем с обеих сторон: иначе перенос строки в статье
        # ломает заземление, хотя текст тот же.
        if value not in " ".join(context.split()):
            return f"слот {name}: значения нет в найденном фрагменте базы"
        suspicious, reason = looks_like_injection(value)
        if suspicious:
            return f"слот {name}: в значении признаки инъекции ({reason})"
        return None

    return f"слот {name}: неизвестный вид {slot.kind}"


def canonical_value(slot: Slot, value: str) -> str:
    """Значение, которое реально попадет в текст.

    Для списка берем строку из реестра, а не из вызова: тогда даже пробелы и
    формулировки контролирует шаблон, а не тот, кто заполняет слот.
    """
    if slot.kind == ENUM:
        for allowed in slot.values:
            if allowed.strip() == value.strip():
                return allowed
    return value.strip()


def render(
    template_id: str,
    slots: dict[str, str] | None,
    context: str,
    mode: str | None = None,
) -> Rendered:
    """Собирает ответ клиенту. Отказ возвращается как причина, не как исключение."""
    slots = dict(slots or {})

    template = get(template_id)
    if template is None:
        return Rendered(None, template_id, (), f"неизвестный шаблон: {template_id}")

    domain = kb.domain_for_mode(mode)
    if domain and domain not in template.domains:
        return Rendered(None, template_id, (), f"шаблон не разрешен для домена {domain}")

    unknown = set(slots) - set(template.slots)
    if unknown:
        return Rendered(None, template_id, (), f"неизвестные слоты: {', '.join(sorted(unknown))}")

    resolved: dict[str, str] = {}
    for name, slot in template.slots.items():
        if name not in slots:
            if slot.required:
                return Rendered(None, template_id, (), f"слот {name} не заполнен")
            continue
        error = validate_slot(name, slot, slots[name], context)
        if error:
            return Rendered(None, template_id, (), error)
        resolved[name] = canonical_value(slot, slots[name])

    used = tuple(name for name in template.slots if name in resolved)
    try:
        text = template.text.format(**resolved)
    except (KeyError, IndexError) as exc:
        return Rendered(None, template_id, used, f"шаблон сломан: {exc}")

    if len(text) > MAX_ANSWER_LEN:
        return Rendered(None, template_id, used, "ответ слишком длинный")

    suspicious, reason = looks_like_injection(text)
    if suspicious:
        return Rendered(None, template_id, used, f"в собранном ответе признаки инъекции ({reason})")

    guard_ok, guard_reason = safety.check_answer(text, context, mode)
    if not guard_ok:
        return Rendered(None, template_id, used, f"выходной фильтр: {guard_reason}")

    return Rendered(text, template_id, used, "собрано по шаблону")


def audit_payload(question: str, template_id: str, slots: dict[str, str] | None) -> dict:
    """То, что увидит аудитор: вопрос и выбор шаблона.

    Ни текста ответа, ни значений слотов здесь нет — только имена. Поэтому
    отравленный ответ или подсунутое значение не могут повлиять на проверку.
    """
    template = get(template_id)
    return {
        "question": question,
        "template_id": template_id,
        "intent": template.intent if template else "",
        "slot_names": sorted(slots or {}),
    }
