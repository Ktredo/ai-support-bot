# qdrant_rag.py
import logging
import re

from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

import kb
from index_meta import (
    META_VERSION,
    chunks_fingerprint,
    needs_reindex,
    point_id,
    read_meta,
    write_meta,
)

logger = logging.getLogger("RAG_Qdrant")

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
VECTOR_SIZE = 384


class QdrantRAGEngine:
    def __init__(self, txt_path: str, db_path: str = "qdrant_db"):
        self.txt_path = txt_path
        self.db_path = db_path
        self.collection_name = "knowledge_base"

        logger.info("Загрузка модели эмбеддингов...")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)

        self.client = QdrantClient(path=db_path)

        self.items: list[tuple[str, str]] = []
        self.chunks: list[str] = []
        self.domains: list[str] = []
        self.bm25 = None
        # Версия базы: входит в ключ кэша ответов, чтобы правка базы
        # автоматически сбрасывала кэш.
        self.version = "noversion"

        self._init_collection()
        self._index_data()
        self._init_bm25()

    def _collection_exists(self) -> bool:
        collections = self.client.get_collections().collections
        return any(c.name == self.collection_name for c in collections)

    def _init_collection(self):
        if not self._collection_exists():
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE)
            )

    def _load_chunks(self) -> list[tuple[str, str]]:
        items = kb.load_chunks(self.txt_path)
        if not items:
            logger.error(f"База знаний пуста или файл {self.txt_path} не найден!")

        by_domain: dict[str, int] = {}
        for domain, _ in items:
            by_domain[domain] = by_domain.get(domain, 0) + 1
        if by_domain:
            logger.info(
                "Нарезано %s кусков: %s",
                len(items),
                ", ".join(f"{d}={n}" for d, n in sorted(by_domain.items())),
            )

        parsed, unparsed = kb.parse_coverage(items)
        if unparsed:
            logger.warning(
                "Быстрый путь не увидит %s из %s кусков: нет пары «ВОПРОС: … ОТВЕТ: …». "
                "Если формат базы менялся — это тихая потеря статей.",
                unparsed,
                parsed + unparsed,
            )
        return items

    def _recreate_collection(self):
        if self._collection_exists():
            self.client.delete_collection(collection_name=self.collection_name)
        self._init_collection()

    def _index_data(self):
        self.items = self._load_chunks()
        self.chunks = [text for _, text in self.items]
        self.domains = [domain for domain, _ in self.items]

        if not self.chunks:
            logger.warning("База знаний пуста — индексировать нечего.")
            return

        fingerprint = chunks_fingerprint(self.items, EMBEDDING_MODEL, VECTOR_SIZE)
        self.version = fingerprint
        points_count = self.client.count(collection_name=self.collection_name).count
        reindex, reason = needs_reindex(
            read_meta(self.db_path), fingerprint, points_count, len(self.chunks)
        )

        if not reindex:
            logger.info(f"Индекс актуален: {points_count} векторов ({reason}).")
            return

        logger.info(f"Переиндексация ({reason}): {len(self.chunks)} кусков...")
        self._recreate_collection()

        points = [
            models.PointStruct(
                # Домен входит в id: одинаковый текст в разных разделах — разные точки.
                id=point_id(f"{domain}\x1f{text}"),
                vector=self.embedder.encode(text).tolist(),
                payload={"text": text, "domain": domain},
            )
            for domain, text in self.items
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)

        write_meta(self.db_path, {
            "version": META_VERSION,
            "model": EMBEDDING_MODEL,
            "vector_size": VECTOR_SIZE,
            "chunks": len(self.chunks),
            "domains": sorted(set(self.domains)),
            "fingerprint": fingerprint,
        })
        logger.info(f"Индекс пересобран: {len(points)} векторов.")

    def _init_bm25(self):
        """Инициализация лексического поиска (BM25)"""
        if not self.chunks:
            return
        logger.info("Инициализация BM25 (точный поиск по словам)...")
        # Извлекаем только буквы и цифры (без знаков препинания)
        tokenized_corpus = [re.findall(r'\w+', doc.lower()) for doc in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def qa_items(self, mode: str | None = None) -> list[tuple[str, str]]:
        """Пары (вопрос, ответ) базы для домена режима — вход быстрого пути."""
        domain = kb.domain_for_mode(mode)
        allowed = None if not domain else {domain, kb.COMMON_DOMAIN}

        pairs: list[tuple[str, str]] = []
        for item_domain, text in self.items:
            if allowed is not None and item_domain not in allowed:
                continue
            qa = kb.parse_qa(text)
            if qa:
                pairs.append(qa)
        return pairs

    def qa_records(self, mode: str | None = None) -> list[tuple[str, str, str]]:
        """Пары (вопрос, ответ, текст чанка) — вход правил выбора шаблона."""
        domain = kb.domain_for_mode(mode)
        allowed = None if not domain else {domain, kb.COMMON_DOMAIN}

        records: list[tuple[str, str, str]] = []
        for item_domain, text in self.items:
            if allowed is not None and item_domain not in allowed:
                continue
            qa = kb.parse_qa(text)
            if qa:
                records.append((qa[0], qa[1], text))
        return records

    def question_texts(self) -> list[str]:
        """Вопросы базы: нужны как корпус для весов слов в триаже."""
        return [qa[0] for qa in (kb.parse_qa(text) for _, text in self.items) if qa]

    def _domain_filter(self, domain: str | None):
        """Фильтр Qdrant: свой домен плюс общие факты."""
        if not domain:
            return None
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="domain",
                    match=models.MatchAny(any=[domain, kb.COMMON_DOMAIN]),
                )
            ]
        )

    def get_context(self, question: str, mode: str | None = None) -> str:
        if not self.chunks:
            return "База знаний пуста."

        domain = kb.domain_for_mode(mode)
        allowed = None if not domain else {domain, kb.COMMON_DOMAIN}

        # 1. Векторный поиск (Qdrant) с фильтром по домену режима
        q_emb = self.embedder.encode(question).tolist()
        qdrant_hits = self.client.query_points(
            collection_name=self.collection_name,
            query=q_emb,
            limit=10,
            query_filter=self._domain_filter(domain),
        ).points
        qdrant_texts = [hit.payload["text"] for hit in qdrant_hits]

        # 2. Лексический поиск (BM25) по тем же доменам
        tokenized_query = re.findall(r'\w+', question.lower())
        bm25_scores = self.bm25.get_scores(tokenized_query)

        order = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
        if allowed is not None:
            order = [i for i in order if self.domains[i] in allowed]
        top_bm25_indices = order[:10]
        bm25_texts = [self.chunks[i] for i in top_bm25_indices]

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores = {}
        k = 60

        for rank, text in enumerate(qdrant_texts):
            rrf_scores[text] = rrf_scores.get(text, 0) + (1 / (k + rank + 1))

        for rank, text in enumerate(bm25_texts):
            rrf_scores[text] = rrf_scores.get(text, 0) + (1 / (k + rank + 1))

        # Берем топ-3
        best_texts = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:3]

        return "\n\n".join([text for text, score in best_texts])
