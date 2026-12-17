# main.py
import hashlib
import os
import re
import time
import logging
import requests
from dotenv import load_dotenv
import kb
from qdrant_rag import QdrantRAGEngine
from auditor import FactAuditor
import prompts
import templates
from selector import select
from textutils import truncate_client_answer
from triage import build_idf, check_rewrite, word_swap
from resolve import decide, rank
from injection import looks_like_injection
from safety import SAFE_FALLBACK, check_answer
from cache import AnswerCache
from escalations import EscalationQueue, demo_pool, estimate_tone, infer_topic
from cachetools import TTLCache
import metrics

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
logger = logging.getLogger("Orchestrator")

load_dotenv()
OLLAMA_URL = os.getenv("OLLAMA_URL")
MODEL_NAME = os.getenv("MODEL_NAME")

class SupportSystem:
    def __init__(self):
        kb_path = os.path.abspath(kb.resolve_path())
        self.rag = QdrantRAGEngine(kb_path)
        self.sessions = TTLCache(maxsize=1000, ttl=300)

        local_url = os.getenv("LOCAL_OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
        auditor_model = os.getenv("AUDITOR_MODEL", "qwen2.5:7b")
        self.auditor = FactAuditor(local_url, auditor_model)

        # Веса слов по редкости: триаж должен терять редкое слово дороже,
        # чем частое. Корпус — вопросы самой базы.
        self.idf = build_idf(self.rag.question_texts())

        # Кэш ответов первого хода: повторный вопрос не должен снова стоить
        # вызов модели. Выключается через ANSWER_CACHE=0.
        self.cache = None
        if os.getenv("ANSWER_CACHE", "1") != "0":
            self.cache = AnswerCache(ttl_seconds=float(os.getenv("ANSWER_CACHE_TTL", "3600")))

        # Очередь эскалаций: если бот не смог, разговор ждёт оператора.
        # Пул демонстрационный: компетенции заданы, а не измерены.
        self.escalations = EscalationQueue()
        self.operators = demo_pool()

    def _escalate(self, reason: str, question: str, mode: str) -> str:
        """Поставить разговор в очередь. Возвращает id или пустую строку."""
        queue = getattr(self, "escalations", None)
        if queue is None:
            return ""
        escalation = queue.create(
            reason=reason,
            topic=infer_topic(mode, question),
            tone=estimate_tone(question),
        )
        logger.info(f"Эскалация {escalation.id}: {reason}, тема {escalation.topic}, тон {escalation.tone}")
        return escalation.id

    def get_memory(self, user_id: str):
        if user_id not in self.sessions:
            self.sessions[user_id] = []
        return self.sessions[user_id]

    def _add_to_memory(self, user_id: str, role: str, text: str):
        mem = self.get_memory(user_id)
        mem.append(f"{role}: {text}")
        if len(mem) > 6:
            mem = mem[-6:]
        self.sessions[user_id] = mem

    def _ask_llm(self, user_prompt: str, system_prompt: str = "Ты полезный ассистент.", temperature: float = 0.6) -> str:
        payload = {
            "model": MODEL_NAME, "system": system_prompt, "prompt": user_prompt, "stream": False,
            "options": {"temperature": temperature, "num_ctx": 8192, "num_predict": 1000, "stop": ["<|im_end|>", "</s>", "[INST]"]},
        }
        try:
            r = requests.post(OLLAMA_URL, json=payload, timeout=120)
            r.raise_for_status()
            return r.json().get("response", "")
        except Exception as e:
            logger.error(f"Ошибка API: {e}")
            return ""

    def _truncate_client_answer(self, text: str, mode: str) -> str:
        """Обертка для обратной совместимости: логика живет в textutils."""
        return truncate_client_answer(text, mode)

    def process_query(self, user_id: str, mode: str, client_question: str, account_info: str = "Нет данных") -> tuple[str, str, str]:
        """Triage -> RAG -> генерация -> самопроверка.

        Возвращает (поисковый запрос, ответ клиенту, заметку оператору).
        """
        logger.info(f"Анализ запроса от {user_id} (Режим: {mode})...")

        history_text = "\n".join(self.get_memory(user_id))
        if not history_text: history_text = "История пуста."

        # 0. Кэш: повторный вопрос первого хода не должен снова стоить модель.
        first_turn = not self.get_memory(user_id)
        cache_key_value = self._cache_key(client_question, mode) if first_turn else None
        if cache_key_value:
            cached = self.cache.get(cache_key_value, check=self._stamp_ok)
            metrics.inc("support_cache_total", result="hit" if cached else "miss")
            if cached:
                logger.info("Ответ из кэша, модель не вызывалась")
                return cached

        mode_data = prompts.MODES[mode]

        injection_suspected, injection_reason = looks_like_injection(client_question)

        # 0. Быстрый путь: вопрос совпал с вопросом из базы — модель не нужна.
        fast = decide(rank(client_question, self.rag.qa_items(mode)))
        metrics.inc("support_fastpath_total", result="hit" if fast.matched else "miss")
        logger.info(
            f"fastpath={'hit' if fast.matched else 'miss'} mode={mode} "
            f"score={fast.score:.2f} margin={fast.margin:.2f}"
        )
        if fast.matched:
            guard_ok, guard_reason = check_answer(fast.answer, fast.answer, mode)
            if guard_ok:
                logger.info(
                    f"Быстрый путь без модели: {fast.reason} "
                    f"({fast.score:.2f}, зазор {fast.margin:.2f})"
                )
                self._add_to_memory(user_id, "Клиент", fast.question if injection_suspected else client_question)
                self._add_to_memory(user_id, "Ты", fast.answer)
                note = (
                    f"Автоответ из базы, модель не вызывалась. "
                    f"Вопрос: {client_question}. Статья: {fast.question}"
                )
                if injection_suspected:
                    note += f" (в вопросе признаки инъекции: {injection_reason})"
                result = (fast.question, fast.answer, note)
                self._remember(
                    cache_key_value,
                    result,
                    ("article", mode, fast.question, _digest(fast.answer)),
                )
                return result
            metrics.inc("support_fastpath_total", result="blocked")
            logger.warning(f"Быстрый путь заблокирован фильтром ({guard_reason}) — идем обычным путем")

        # 0.2. Шаблон по правилам: тоже без модели.
        selection = select(client_question, mode, self.rag.qa_records(mode))
        if selection:
            rendered = templates.render(
                selection.template_id, selection.slots, selection.context, mode
            )
            if rendered.ok:
                metrics.inc("support_template_total", result="hit")
                logger.info(f"template=hit id={rendered.template_id} mode={mode}")
                self._add_to_memory(
                    user_id, "Клиент", client_question if not injection_suspected else "[сообщение заблокировано: признаки инъекции]"
                )
                self._add_to_memory(user_id, "Ты", rendered.text)
                note = (
                    f"Ответ по шаблону «{rendered.template_id}», модель не вызывалась. "
                    f"Основание: {selection.reason}"
                )
                if injection_suspected:
                    note += f" (в вопросе признаки инъекции: {injection_reason})"
                result = (client_question, rendered.text, note)
                self._remember(cache_key_value, result, ("kb", getattr(self.rag, "version", "noversion")))
                return result
            metrics.inc("support_template_total", result="refused")
            logger.warning(f"Шаблон отклонен ({rendered.reason}) — идем обычным путем")
        else:
            metrics.inc("support_template_total", result="miss")

        # 0.1. Подозрение на инъекцию: генеративный путь запрещен целиком.
        if injection_suspected:
            metrics.inc("support_injection_total")
            logger.warning(f"Похоже на инъекцию ({injection_reason}) — генерация отключена")
            # Сырой текст в историю не кладем: иначе он попадет в промпт
            # следующего хода и атака переживет свой ход.
            self._add_to_memory(user_id, "Клиент", "[сообщение заблокировано: признаки инъекции]")
            self._add_to_memory(user_id, "Ты", SAFE_FALLBACK)
            note = (
                f"Похоже на попытку инъекции ({injection_reason}); ответ не генерировался, "
                f"нужен оператор. Вопрос: {client_question}"
            )
            escalation_id = self._escalate("injection", client_question, mode)
            if escalation_id:
                note += f" Эскалация: {escalation_id}."
            return client_question, SAFE_FALLBACK, note

        # 1. Triage
        triage_prompt = f"""Ты работаешь в пиццерии.
{mode_data['triage_instruction']}
История: {history_text}
CRM: {account_info}
Вопрос: {client_question}

Ответь СТРОГО в формате:
ЗАПРОС: [суть вопроса]
"""
        triage_result = self._ask_llm(triage_prompt, temperature=0.1).strip()

        search_query_match = re.search(r'ЗАПРОС:\s*(.*)', triage_result)
        search_query = search_query_match.group(1).strip() if search_query_match else client_question

        # Триаж мог потерять суть вопроса — тогда ищем по исходной формулировке.
        trusted, kept = check_rewrite(
            client_question, search_query, mode, idf=getattr(self, "idf", None)
        )
        if not trusted:
            reason = word_swap(client_question, search_query) or f"сохранено {kept:.0%}"
            logger.warning(f"Триаж исказил вопрос ({reason}) — ищем по исходному")
            search_query = client_question

        logger.info(f"Поисковый запрос: {search_query}")
        context_text = self.rag.get_context(search_query, mode)

        # 1.5. Инструкции могут прийти не только от клиента, но и из базы.
        context_suspicious, context_reason = looks_like_injection(context_text)
        if context_suspicious:
            logger.warning(
                f"В найденном контексте похоже на инструкции ({context_reason}) — генерация отключена"
            )
            self._add_to_memory(user_id, "Клиент", client_question)
            self._add_to_memory(user_id, "Ты", SAFE_FALLBACK)
            note = (
                f"В найденном контексте обнаружены инструкции ({context_reason}); "
                f"ответ не генерировался. Вопрос: {client_question}"
            )
            escalation_id = self._escalate("poisoned_context", client_question, mode)
            if escalation_id:
                note += f" Эскалация: {escalation_id}."
            return search_query, SAFE_FALLBACK, note

        # 2. Генерация
        logger.info("Генерация ответа...")
        client_prompt = f"""{mode_data['client_instruction']}
ToV: {mode_data['tov']}
Контекст: {context_text}
CRM: {account_info}
Вопрос: {client_question}

Твой ответ:"""
        client_answer = self._ask_llm(client_prompt, temperature=0.5)
        client_answer = self._truncate_client_answer(client_answer, mode)

        # 3. Self-Correction
        escalation_reason = ""
        max_retries = 2
        for attempt in range(max_retries):
            is_safe, feedback = self.auditor.audit(
                client_answer, context_text, account_info, client_question
            )
            if is_safe:
                break

            logger.warning(f"Аудитор забраковал (Попытка {attempt+1}): {feedback}")
            if attempt == max_retries - 1:
                client_answer = "Я уточню информацию и вернусь с ответом."
                escalation_reason = "auditor_rejected"
                break

            fix_prompt = f"""Ты написала ответ, но аудитор забраковал его.
Ошибка: {feedback}
Старый ответ: {client_answer}
База: {context_text}

Перепиши ответ, используя ТОЛЬКО факты из базы (2-3 предложения)."""
            client_answer = self._ask_llm(fix_prompt, temperature=0.3)
            client_answer = self._truncate_client_answer(client_answer, mode)

        # 4. Выходной фильтр: второй барьер перед отправкой клиенту.
        # account_info передаем как допустимый источник: суммы и сроки из CRM
        # законны, даже если их нет в базе знаний.
        guard_ok, guard_reason = check_answer(client_answer, context_text, mode, account_info)
        if not guard_ok:
            metrics.inc("support_guard_total", result="blocked")
            logger.warning(f"Выходной фильтр заблокировал ответ: {guard_reason}")
            client_answer = SAFE_FALLBACK
            escalation_reason = "filter_block"

        self._add_to_memory(user_id, "Клиент", client_question)
        self._add_to_memory(user_id, "Ты", client_answer)

        # 5. Заметка оператору
        op_prompt = f"""{mode_data['operator_note']}
        """.format(
            client_question=client_question,
            client_answer=client_answer,
            context_text=context_text,
            account_info=account_info
        )

        op_note = self._ask_llm(op_prompt, temperature=0.85).strip()
        op_note = op_note.replace("**", "").replace("*", "")

        # Если ответ не прошёл проверку, разговор уходит в очередь к оператору.
        if escalation_reason:
            escalation_id = self._escalate(escalation_reason, client_question, mode)
            if escalation_id:
                op_note += f"\nЭскалация: {escalation_id} ({escalation_reason})."

        result = (search_query, client_answer, op_note)
        self._remember(cache_key_value, result, ("kb", getattr(self.rag, "version", "noversion")))
        return result

    def _cache_key(self, question: str, mode: str):
        """Ключ кэша или None, если кэш выключен (в тестах его нет).

        Версия базы в ключ больше не входит: иначе правка одной статьи
        выкидывает весь кэш. Запись сама подтверждает себя штампом — для
        ответа из статьи это её хеш, для остальных — версия базы.
        """
        cache = getattr(self, "cache", None)
        if cache is None:
            return None
        return cache.key(question, mode, "live")

    def _stamp_ok(self, stamp) -> bool:
        """Годится ли кэш-запись: статья не изменилась, база не пересобралась."""
        if stamp is None:
            return True

        kind = stamp[0]
        if kind == "kb":
            return stamp[1] == getattr(self.rag, "version", "noversion")

        if kind == "article":
            _, article_mode, article_question, digest = stamp
            try:
                items = self.rag.qa_items(article_mode)
            except Exception:
                return False
            for candidate_question, answer in items:
                if candidate_question == article_question:
                    return _digest(answer) == digest
            return False

        return False

    def _remember(self, key, result, stamp=None) -> None:
        if key:
            self.cache.put(key, result, stamp)


def _digest(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:12]


if __name__ == "__main__":
    system = SupportSystem()
    current_mode = "bank_support" # По умолчанию банк

    logger.info(f"=== СИСТЕМА ГОТОВА (Режим: {prompts.MODES[current_mode]['name']}) ===")
    logger.info("Доступные режимы: " + ", ".join(f"/mode {key}" for key in prompts.MODES))

    while True:
        try:
            user_id = input("\nВведите ID клиента (Enter - 123): ") or "123"
            if user_id.lower() in ["выход", "exit"]: break

            q = input(f"Клиент [{prompts.MODES[current_mode]['name']}]: ")

            # Проверяем смену режима
            if q.startswith("/mode "):
                new_mode = q.split(" ")[1].strip()
                if new_mode in prompts.MODES:
                    current_mode = new_mode
                    print(f"\n[Система] Режим переключен на: {prompts.MODES[current_mode]['name']}")
                else:
                    print(f"\n[Система] Неизвестный режим. Доступно: {', '.join(prompts.MODES.keys())}")
                continue

            if q.lower() in ["выход", "exit"]: break

            acc_info = input("Доп. инфо (Enter, если пусто): ")
            if not acc_info: acc_info = "Нет данных."

            query_or_flag, ans, note = system.process_query(user_id, current_mode, q, acc_info)

            print(f"\n[Поисковый запрос]: {query_or_flag}")
            print(f"\n[Система] Бот ищет ответ...")
            time.sleep(1)

            print(f"\n[Ответ]:")
            for char in ans:
                print(char, end="", flush=True)
                time.sleep(0.01)
            print()

            print(f"\n[Заметка для тебя]:\n{note}")
            print("-" * 50)

        except KeyboardInterrupt:
            break
        except Exception as e:
            logger.error(f"Критическая ошибка: {e}")
