"""AI-тренер: LLM формулирует разбор, но НЕ придумывает шахматные варианты.

Гарантии:
1. В промпт передаются только проверенные факты (``report.build_facts``): ходы,
   оценки и варианты Stockfish, мотивы, найденные по правилам.
2. Ответ проверяется ``validate_text``: каждый ход в нотации (SAN, включая русские
   обозначения фигур), которого нет среди фактов, считается выдумкой — предложение
   с ним удаляется. Если удалено слишком много, используется детерминированный отчёт.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

import chess

from ..analysis.report import allowed_moves, build_facts, render_markdown
from ..analysis.review import GameReview
from .providers import LLMError, LLMProvider

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """Ты — опытный шахматный тренер. Пиши по-русски, дружелюбно и конкретно.
Тебе передан JSON с ПРОВЕРЕННЫМИ фактами анализа партии движком Stockfish.

Строгие правила:
- Упоминай ТОЛЬКО ходы и варианты, которые есть в JSON (поля move, best_move, best_line, line, opponent_refutation). Никогда не придумывай новых ходов и вариантов и не продлевай варианты.
- Не меняй оценки и проценты — приводи их как есть.
- Если для вывода нет данных, говори об общих принципах без конкретных ходов.
- Используй английскую нотацию ходов (Nf3, Qxd5, O-O), как в JSON.

Структура ответа (Markdown):
## Общая оценка партии
## Почему лучшие ходы были лучшими
## Ваши ошибки
## Упущенные тактические возможности
## План игры, который следовало выбрать
## Как улучшить дебют, миттельшпиль и эндшпиль
"""

_RU_PIECES = {"Кр": "K", "Ф": "Q", "Л": "R", "С": "B", "К": "N"}
_SAN_RE = re.compile(
    r"(?<![\w-])("
    r"O-O-O|O-O|0-0-0|0-0"
    r"|(?:Кр|[KQRBNФЛСК])[a-h]?[1-8]?[x:]?[a-h][1-8](?:=[QRBNФЛСК])?"
    r"|[a-h][x:][a-h][1-8](?:=[QRBNФЛСК])?"
    r"|[a-h][1-8]=[QRBNФЛСК]"
    r")[+#]?(?![\w])"
)
# пешечные ходы без взятия («e4») неотличимы от названия поля — проверяем их,
# только если перед ними номер хода: «12. e4», «12... e5»
_NUMBERED_PAWN_RE = re.compile(r"\b\d+\s*\.(?:\.\.)?\s*([a-h][1-8])(?![\w=])")


def normalize_san(token: str) -> str:
    t = token.strip().rstrip("+#!?").replace(":", "x").replace("0-0-0", "O-O-O").replace("0-0", "O-O")
    for ru, en in _RU_PIECES.items():
        if t.startswith(ru):
            t = en + t[len(ru) :]
            break
    if "=" in t:
        head, promo = t.split("=", 1)
        t = f"{head}={_RU_PIECES.get(promo, promo)}"
    return t


def extract_moves(text: str) -> list[str]:
    moves = [m.group(1) for m in _SAN_RE.finditer(text)]
    moves += [m.group(1) for m in _NUMBERED_PAWN_RE.finditer(text)]
    return moves


@dataclass
class ValidationResult:
    text: str
    removed: list[str]
    total_sentences: int

    @property
    def removed_ratio(self) -> float:
        return len(self.removed) / max(1, self.total_sentences)


def validate_text(text: str, allowed: set[str]) -> ValidationResult:
    """Удаляет предложения с ходами, которых нет в фактах."""
    allowed_norm = {normalize_san(a) for a in allowed}
    out_lines: list[str] = []
    removed: list[str] = []
    total = 0
    for line in text.splitlines():
        if line.lstrip().startswith("#") or not line.strip():
            out_lines.append(line)
            continue
        parts = re.split(r"(?<=[.!?…])\s+(?=[A-ZА-ЯЁ*\-•\d])", line)
        kept: list[str] = []
        for part in parts:
            total += 1
            bad = [m for m in extract_moves(part) if normalize_san(m) not in allowed_norm]
            if bad:
                removed.append(part)
                log.info("LLM упомянул непроверенные ходы %s — предложение удалено", bad)
            else:
                kept.append(part)
        if kept:
            out_lines.append(" ".join(kept))
    return ValidationResult("\n".join(out_lines).strip(), removed, total)


@dataclass
class CoachResult:
    markdown: str
    used_llm: bool
    note: str = ""


class Coach:
    def __init__(self, provider: LLMProvider | None) -> None:
        self.provider = provider

    def explain(self, review: GameReview, color: chess.Color, headers: dict[str, str] | None = None) -> CoachResult:
        base = render_markdown(review, color, headers)
        if self.provider is None:
            return CoachResult(base, used_llm=False)
        facts = build_facts(review, color, headers)
        user = "Факты анализа партии (JSON):\n" + json.dumps(facts, ensure_ascii=False, indent=1)
        try:
            raw = self.provider.complete(SYSTEM_PROMPT, user)
        except LLMError as exc:
            log.warning("LLM недоступна: %s", exc)
            return CoachResult(base, used_llm=False, note=f"LLM недоступна ({exc}); показан отчёт по фактам Stockfish.")
        check = validate_text(raw, allowed_moves(review))
        if check.removed_ratio > 0.3 or len(check.text) < 200:
            return CoachResult(
                base,
                used_llm=False,
                note="Ответ LLM содержал непроверенные варианты и был отклонён; показан отчёт по фактам Stockfish.",
            )
        note = f"Удалено предложений с непроверенными ходами: {len(check.removed)}." if check.removed else ""
        md = check.text + "\n\n---\n\n*Ниже — исходные проверенные данные Stockfish.*\n\n" + base.replace("# Разбор партии", "## Данные Stockfish", 1)
        return CoachResult(md, used_llm=True, note=note)
