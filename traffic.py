# traffic.py
"""Разбор логов и подсчет покрытия: сколько запросов закрыто без модели.

Чистые функции: ни файлов, ни сети. На вход — строки лога, на выход —
сводка по дням. Логи пишутся без текста вопроса (только `fastpath=`,
`template=`, `mode=`, `score=`, `margin=`), поэтому считать можно на боевом
трафике, не трогая персональные данные.
"""
import re
from dataclasses import dataclass

DATE_RE = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})")
FASTPATH_RE = re.compile(r"\bfastpath=(?P<status>hit|miss)\b")
TEMPLATE_RE = re.compile(r"\btemplate=hit\b(?:\s+id=(?P<id>[\w-]+))?")
MODE_RE = re.compile(r"\bmode=(?P<mode>[\w-]+)")
SCORE_RE = re.compile(r"\bscore=(?P<score>\d+(?:\.\d+)?)")
MARGIN_RE = re.compile(r"\bmargin=(?P<margin>\d+(?:\.\d+)?)")

UNKNOWN_DAY = "без даты"


@dataclass(frozen=True)
class Event:
    """Одно событие из лога: либо решение быстрого пути, либо попадание в шаблон."""

    date: str
    kind: str  # "fastpath" | "template"
    status: str  # "hit" | "miss" | "template"
    mode: str
    score: float | None = None
    margin: float | None = None
    template_id: str | None = None


@dataclass(frozen=True)
class DayStats:
    total: int = 0
    fast_hits: int = 0
    template_hits: int = 0
    scored_hits: int = 0
    score_sum: float = 0.0

    @property
    def answered_without_model(self) -> int:
        return self.fast_hits + self.template_hits

    @property
    def coverage(self) -> float:
        return self.answered_without_model / self.total if self.total else 0.0

    @property
    def fast_rate(self) -> float:
        return self.fast_hits / self.total if self.total else 0.0

    @property
    def template_rate(self) -> float:
        return self.template_hits / self.total if self.total else 0.0

    @property
    def avg_score(self) -> float:
        return self.score_sum / self.scored_hits if self.scored_hits else 0.0

    def plus(self, event: Event) -> "DayStats":
        if event.kind == "fastpath":
            is_hit = event.status == "hit"
            scored = is_hit and event.score is not None
            return DayStats(
                total=self.total + 1,
                fast_hits=self.fast_hits + (1 if is_hit else 0),
                template_hits=self.template_hits,
                scored_hits=self.scored_hits + (1 if scored else 0),
                score_sum=self.score_sum + (event.score if scored else 0.0),
            )
        return DayStats(
            total=self.total,
            fast_hits=self.fast_hits,
            template_hits=self.template_hits + 1,
            scored_hits=self.scored_hits,
            score_sum=self.score_sum,
        )


def parse_line(line: str) -> Event | None:
    """Достает из строки лога одно событие. Чужие строки возвращают None."""
    if not line:
        return None

    # Windows-логи часто начинаются с BOM: без снятия дата у первой строки
    # не распознается и запрос уезжает в «без даты».
    line = line.lstrip("\ufeff")

    mode_match = MODE_RE.search(line)
    status_match = FASTPATH_RE.search(line)

    if status_match:
        score_match = SCORE_RE.search(line)
        margin_match = MARGIN_RE.search(line)
        return Event(
            date=_date(line),
            kind="fastpath",
            status=status_match.group("status"),
            mode=mode_match.group("mode") if mode_match else "",
            score=float(score_match.group("score")) if score_match else None,
            margin=float(margin_match.group("margin")) if margin_match else None,
        )

    template_match = TEMPLATE_RE.search(line)
    if template_match:
        return Event(
            date=_date(line),
            kind="template",
            status="template",
            mode=mode_match.group("mode") if mode_match else "",
            template_id=template_match.group("id"),
        )

    return None


def _date(line: str) -> str:
    match = DATE_RE.match(line)
    return match.group("date") if match else UNKNOWN_DAY


def summarize(lines, mode: str | None = None) -> dict[str, DayStats]:
    """Сводка по дням. Опционально — только по одному режиму."""
    days: dict[str, DayStats] = {}
    for line in lines:
        event = parse_line(line)
        if event is None:
            continue
        if mode and event.mode != mode:
            continue
        days[event.date] = days.get(event.date, DayStats()).plus(event)
    return dict(sorted(days.items()))


def totals(days: dict[str, DayStats]) -> DayStats:
    total = DayStats()
    for stats in days.values():
        total = DayStats(
            total=total.total + stats.total,
            fast_hits=total.fast_hits + stats.fast_hits,
            template_hits=total.template_hits + stats.template_hits,
            scored_hits=total.scored_hits + stats.scored_hits,
            score_sum=total.score_sum + stats.score_sum,
        )
    return total
