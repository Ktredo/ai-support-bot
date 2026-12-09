# metrics.py
"""Метрики в формате Prometheus, без внешних зависимостей.

Счётчики и гистограмма латентности. Этого хватает, чтобы ответить на вопросы,
которые на собеседовании задают первыми: сколько запросов, какая p95, сколько
ответов без модели, сколько заглушек.
"""
import threading
from collections import defaultdict

# Границы корзин для латентности, секунды.
BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0)

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

_lock = threading.Lock()
_counters: dict[tuple, float] = defaultdict(float)
_histograms: dict[tuple, dict] = {}


def _key(name: str, labels: dict) -> tuple:
    return (name, tuple(sorted((k, str(v)) for k, v in labels.items())))


def inc(name: str, value: float = 1.0, **labels) -> None:
    with _lock:
        _counters[_key(name, labels)] += value


def observe(name: str, value: float, **labels) -> None:
    with _lock:
        key = _key(name, labels)
        state = _histograms.get(key)
        if state is None:
            state = {
                "buckets": {bound: 0 for bound in BUCKETS},
                "sum": 0.0,
                "count": 0,
            }
            _histograms[key] = state

        state["sum"] += value
        state["count"] += 1
        for bound in BUCKETS:
            if value <= bound:
                state["buckets"][bound] += 1


def _labels_render(labels: tuple) -> str:
    if not labels:
        return ""
    body = ",".join(f'{name}="{value}"' for name, value in labels)
    return "{" + body + "}"


def render() -> str:
    """Текст в формате, который понимает Prometheus."""
    lines: list[str] = []

    with _lock:
        counters = dict(_counters)
        histograms = {key: dict(value) for key, value in _histograms.items()}

    by_name: dict[str, list] = defaultdict(list)
    for (name, labels), value in counters.items():
        by_name[name].append((labels, value))

    for name in sorted(by_name):
        lines.append(f"# TYPE {name} counter")
        for labels, value in sorted(by_name[name]):
            lines.append(f"{name}{_labels_render(labels)} {value:g}")

    for (name, labels), state in sorted(histograms.items()):
        lines.append(f"# TYPE {name} histogram")
        for bound in BUCKETS:
            bucket_labels = labels + ((("le", f"{bound:g}")),)
            lines.append(
                f"{name}_bucket{_labels_render(bucket_labels)} {state['buckets'][bound]}"
            )
        inf_labels = labels + ((("le", "+Inf")),)
        lines.append(f"{name}_bucket{_labels_render(inf_labels)} {state['count']}")
        lines.append(f"{name}_sum{_labels_render(labels)} {state['sum']:g}")
        lines.append(f"{name}_count{_labels_render(labels)} {state['count']}")

    return "\n".join(lines) + "\n" if lines else ""


def snapshot() -> dict:
    """Снимок значений для тестов."""
    with _lock:
        return {
            "counters": {_key_str(key): value for key, value in _counters.items()},
            "histograms": {
                _key_str(key): {"count": value["count"], "sum": value["sum"]}
                for key, value in _histograms.items()
            },
        }


def _key_str(key: tuple) -> str:
    name, labels = key
    return f"{name}{_labels_render(labels)}"


def reset() -> None:
    """Очистить все метрики. Нужно в тестах, чтобы они не влияли друг на друга."""
    with _lock:
        _counters.clear()
        _histograms.clear()
