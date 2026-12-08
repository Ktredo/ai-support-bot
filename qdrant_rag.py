# qdrant_rag.py
import os
import re
import logging
from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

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

        self.chunks = []
        self.bm25 = None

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

    def _load_chunks(self):
        if not os.path.exists(self.txt_path):
            logger.error(f"Файл {self.txt_path} не найден!")
            return []
        with open(self.txt_path, "r", encoding="utf-8") as f:
            text = f.read()

        # Разделяем текст на блоки по пустым строкам (двойной перенос)
        # Это идеально работает и для "ВОПРОС-ОТВЕТ", и для обычных фактов
        blocks = re.split(r'\n\s*\n', text)

        chunks = []
        for block in blocks:
            block = block.strip()
            if not block or len(block) < 50:
                continue

            # Если блок получился слишком огромным (например, сплошной текст без абзацев)
            # То режем его по предложениям
            if len(block) > 1000:
                sentences = re.split(r'(?<=[.!?]) +', block)
                current_chunk = ""
                for sentence in sentences:
                    if len(current_chunk) + len(sentence) < 800:
                        current_chunk += sentence + " "
                    else:
                        if len(current_chunk.strip()) > 50:
                            chunks.append(current_chunk.strip())
                        current_chunk = sentence + " "
                if len(current_chunk.strip()) > 50:
                    chunks.append(current_chunk.strip())
            else:
                # Если блок нормального размера (один вопрос-ответ или один факт) — берем целиком
                chunks.append(block)

        logger.info(f"Нарезано {len(chunks)} кусков (Q&A и факты).")
        return chunks

    def _recreate_collection(self):
        if self._collection_exists():
            self.client.delete_collection(collection_name=self.collection_name)
        self._init_collection()

    def _index_data(self):
        self.chunks = self._load_chunks()

        if not self.chunks:
            logger.warning("База знаний пуста — индексировать нечего.")
            return

        fingerprint = chunks_fingerprint(self.chunks, EMBEDDING_MODEL, VECTOR_SIZE)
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
                id=point_id(chunk),
                vector=self.embedder.encode(chunk).tolist(),
                payload={"text": chunk},
            )
            for chunk in self.chunks
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)

        write_meta(self.db_path, {
            "version": META_VERSION,
            "model": EMBEDDING_MODEL,
            "vector_size": VECTOR_SIZE,
            "chunks": len(self.chunks),
            "fingerprint": fingerprint,
        })
        logger.info(f"Индекс пересобран: {len(points)} векторов.")

    def _init_bm25(self):
        """Инициализация лексического поиска (BM25)"""
        if not self.chunks:
            return
        logger.info("Инициализация BM25 (точный поиск по словам)...")
        # УЛУЧШЕНИЕ: Извлекаем только буквы и цифры (без знаков препинания)
        tokenized_corpus = [re.findall(r'\w+', doc.lower()) for doc in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def get_context(self, question: str) -> str:
        if not self.chunks:
            return "База знаний пуста."

        # 1. Векторный поиск (Qdrant)
        q_emb = self.embedder.encode(question).tolist()
        qdrant_hits = self.client.query_points(
            collection_name=self.collection_name,
            query=q_emb,
            limit=10
        ).points
        qdrant_texts = [hit.payload["text"] for hit in qdrant_hits]

        # 2. Лексический поиск (BM25)
        # УЛУЧШЕНИЕ: Очищаем вопрос от знаков препинания
        tokenized_query = re.findall(r'\w+', question.lower())
        bm25_scores = self.bm25.get_scores(tokenized_query)

        top_bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:10]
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
