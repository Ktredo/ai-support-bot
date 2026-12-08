# index_meta.py
"""Метаданные индекса: когда базу знаний нужно переиндексировать.

Раньше индекс собирался только при пустой коллекции (`if count == 0`), поэтому
после правки knowledge_base.txt бот продолжал отвечать по старым векторам.
Здесь лежит чистая логика решения — без Qdrant и без эмбеддингов, чтобы ее
можно было тестировать отдельно.
"""
import hashlib
import json
import uuid
from pathlib import Path

META_VERSION = 2
META_FILENAME = "index_meta.json"


def chunks_fingerprint(items, model: str, vector_size: int, version: int = META_VERSION) -> str:
    """Отпечаток набора чанков и модели, которой они векторизованы.

    items — пары (домен, текст). Домен входит в отпечаток: если кусок перенесли
    в другой раздел, индекс тоже надо пересобрать.
    """
    items = list(items)
    digest = hashlib.sha256()
    digest.update(f"{version}|{model}|{vector_size}|{len(items)}".encode("utf-8"))
    for domain, text in items:
        digest.update(b"\x00")
        digest.update(domain.encode("utf-8"))
        digest.update(b"\x1f")
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def point_id(chunk: str) -> str:
    """Детерминированный id точки: одинаковый текст — одна и та же точка.

    Qdrant принимает UUID, поэтому 32 hex-символа оборачиваем в UUID.
    """
    return str(uuid.UUID(hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:32]))


def needs_reindex(meta: dict, fingerprint: str, points_count: int, chunks_count: int) -> tuple[bool, str]:
    """Нужно ли пересобирать индекс. Возвращает (нужно, причина)."""
    if not chunks_count:
        return False, "база знаний пуста"
    if not meta:
        return True, "нет метаданных индекса"
    if meta.get("fingerprint") != fingerprint:
        return True, "база знаний изменилась"
    if points_count != chunks_count:
        return True, f"в коллекции {points_count} векторов, ожидалось {chunks_count}"
    return False, "индекс актуален"


def read_meta(db_path) -> dict:
    """Читает метаданные; любая проблема (нет файла, битый json) — пустой словарь."""
    path = Path(db_path) / META_FILENAME
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_meta(db_path, meta: dict) -> None:
    path = Path(db_path) / META_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
