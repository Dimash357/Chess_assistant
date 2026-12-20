"""Детерминированный текстовый разбор партии по фактам Stockfish.

Используется как основной отчёт (без LLM) и как источник фактов для LLM-тренера.
Все упомянутые ходы и варианты взяты из анализа движка.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import chess

from ..training.openings import default_book
from .classify import PHASE_RU, QUALITY_RU, QUALITY_SYMBOL, Quality
from .features import plan_hints
from .review import GameReview, MoveReview
from .tactics import KIND_RU, detect_motifs

TACTICAL_KINDS = {"mate", "fork", "wins_material", "mate_threat", "discovered", "pin", "sacrifice", "double_check", "promotion"}


@dataclass
class KeyMoment:
    move: MoveReview
    refutation: str = ""  # ответ соперника на ошибку (из варианта Stockfish)
    refutation_motifs: list[str] = field(default_factory=list)
    plan: list[str] = field(default_factory=list)


def _pv_text(move_number: int, white_to_move: bool, sans: list[str], limit: int = 8) -> str:
    parts: list[str] = []
    n = move_number
    white = white_to_move
    for i, s in enumerate(sans[:limit]):
        if white:
            parts.append(f"{n}. {s}")
        else:
            parts.append(f"{n}... {s}" if i == 0 else s)
            n += 1
        white = not white
    return " ".join(parts)


def _refutation(m: MoveReview) -> tuple[str, list[str]]:
    if not m.reply_pv_san:
        return "", []
    board = chess.Board(m.fen_before)
    board.push(chess.Move.from_uci(m.uci))
    try:
        reply = board.parse_san(m.reply_pv_san[0])
    except ValueError:
        return "", []
    return m.reply_pv_san[0], [x.text for x in detect_motifs(board, reply)]


def key_moments(review: GameReview, color: chess.Color, limit: int = 5, min_loss: float = 5.0) -> list[KeyMoment]:
    errors = [m for m in review.moves_of(color) if m.win_loss >= min_loss and m.quality not in ("best", "brilliant", "great", "forced")]
    errors.sort(key=lambda m: m.win_loss, reverse=True)
    out = []
    for m in sorted(errors[:limit], key=lambda m: m.ply):
        ref, ref_motifs = _refutation(m)
        board = chess.Board(m.fen_before)
        out.append(KeyMoment(m, ref, ref_motifs, plan_hints(board, color)[:3]))
    return out


def missed_tactics(review: GameReview, color: chess.Color) -> list[MoveReview]:
    return [
        m
        for m in review.moves_of(color)
        if m.win_loss >= 5 and TACTICAL_KINDS.intersection(m.best_motif_kinds)
    ]


def phase_advice(review: GameReview, color: chess.Color) -> dict[str, str]:
    side = review.side(color)
    moves = review.moves_of(color)
    advice: dict[str, str] = {}
    for phase in ("opening", "middlegame", "endgame"):
        if phase not in side.phase_accuracy:
            continue
        acc = side.phase_accuracy[phase]
        errs = side.phase_errors.get(phase, 0)
        pm = [m for m in moves if m.phase == phase]
        tactical_misses = sum(1 for m in pm if m.win_loss >= 5 and TACTICAL_KINDS.intersection(m.best_motif_kinds))
        blunders = sum(1 for m in pm if m.quality == Quality.BLUNDER.value)
        if phase == "opening":
            if acc >= 85 and errs == 0:
                text = "Дебют сыгран уверенно. Продолжайте углублять свой репертуар и изучать типовые планы выбранных систем."
            else:
                text = (
                    "В дебюте есть потери. Следите за принципами: быстрое развитие лёгких фигур, контроль центра, "
                    "своевременная рокировка, не ходите одной фигурой дважды без причины. Разберите ошибочные ходы "
                    "ниже и запомните рекомендованные Stockfish продолжения."
                )
        elif phase == "middlegame":
            if tactical_misses:
                text = (
                    f"В миттельшпиле упущено тактических возможностей: {tactical_misses}. Перед каждым ходом проверяйте "
                    "шахи, взятия и угрозы (свои и соперника). Решайте тактические задачи на вилки, связки и вскрытые атаки."
                )
            elif blunders:
                text = "В миттельшпиле были зевки. Перед ходом убедитесь, что фигура не остаётся без защиты, и проверьте ответные взятия соперника."
            elif acc >= 85:
                text = "Миттельшпиль сыгран сильно — хорошее понимание плана и тактики."
            else:
                text = "Ищите план на основе пешечной структуры: слабые пешки соперника, открытые линии, безопасность королей. Улучшайте худшую фигуру."
        else:
            if acc >= 85:
                text = "Эндшпиль проведён технично."
            else:
                text = (
                    "В эндшпиле активизируйте короля, создавайте и продвигайте проходные пешки, ставьте ладьи позади "
                    "проходных. Изучите базовые ладейные и пешечные окончания."
                )
        advice[phase] = f"{text} (точность {acc:.0f}%, ошибок: {errs})"
    return advice


def build_facts(review: GameReview, color: chess.Color, headers: dict[str, str] | None = None) -> dict[str, Any]:
    """Сжатый набор ПРОВЕРЕННЫХ фактов для LLM. Только данные движка и правил."""
    side = review.side(color)
    moments = key_moments(review, color)
    facts: dict[str, Any] = {
        "player_color": "белые" if color == chess.WHITE else "чёрные",
        "result": review.result,
        "headers": headers or {},
        "accuracy": side.accuracy,
        "opponent_accuracy": review.side(not color).accuracy,
        "acpl": side.acpl,
        "move_counts": {QUALITY_RU[Quality(k)]: v for k, v in side.counts.items() if v},
        "phase_accuracy": {PHASE_RU[k]: v for k, v in side.phase_accuracy.items()},
        "key_mistakes": [
            {
                "move": km.move.label,
                "quality": QUALITY_RU[Quality(km.move.quality)],
                "phase": PHASE_RU[km.move.phase],
                "win_chance_before": km.move.win_before,
                "win_chance_after": km.move.win_after,
                "eval_after": km.move.eval_after,
                "best_move": km.move.best_san,
                "best_eval": km.move.best_eval,
                "best_line": km.move.best_pv_san[:6],
                "best_move_motifs": km.move.best_motifs,
                "played_move_motifs": km.move.motifs,
                "opponent_refutation": km.refutation,
                "refutation_motifs": km.refutation_motifs,
                "positional_plan": km.plan,
            }
            for km in moments
        ],
        "missed_tactics": [
            {"move": m.label, "best_move": m.best_san, "motifs": [KIND_RU.get(k, k) for k in m.best_motif_kinds], "line": m.best_pv_san[:6]}
            for m in missed_tactics(review, color)[:6]
        ],
        "brilliant_moves": [
            {"move": m.label, "quality": QUALITY_RU[Quality(m.quality)], "reasons": m.brilliancy, "line": m.reply_pv_san[:5]}
            for m in review.moves_of(color)
            if m.quality in ("brilliant", "great")
        ],
        "phase_advice": {PHASE_RU[k]: v for k, v in phase_advice(review, color).items()},
    }
    return facts


def allowed_moves(review: GameReview) -> set[str]:
    """Все ходы в SAN, которые фигурируют в фактах (для валидации ответа LLM)."""
    out: set[str] = set()
    for m in review.moves:
        out.add(m.san)
        out.add(m.best_san)
        out.add(m.second_san)
        out.update(m.best_pv_san)
        out.update(m.reply_pv_san)
    return {s.rstrip("+#!?") for s in out if s}


def render_markdown(review: GameReview, color: chess.Color, headers: dict[str, str] | None = None) -> str:
    side = review.side(color)
    opp = review.side(not color)
    me = "белых" if color == chess.WHITE else "чёрных"
    lines: list[str] = []
    title = ""
    if headers:
        title = f"{headers.get('White', '?')} — {headers.get('Black', '?')}"
    lines.append(f"# Разбор партии {title}".rstrip())
    lines.append("")
    lines.append(f"**Результат:** {review.result} · **Вы играли за {me}** · анализ Stockfish ({review.depth_info})")
    lines.append("")
    info = default_book().classify([m.uci for m in review.moves], review.start_fen)
    if info.opening:
        text = f"**Дебют:** {info.title}"
        if info.gambit and info.gambit.name != info.opening.name:
            text += f" · гамбит: {info.gambit.ru}"
        if info.left_book is not None:
            text += f" · первый ход не из базы дебютов — {review.moves[info.left_book].label}"
        lines += [text, ""]
    lines.append("## Итоги")
    lines.append(f"- Точность: **{side.accuracy:.1f}%** (соперник: {opp.accuracy:.1f}%)")
    lines.append(f"- Средняя потеря (ACPL): **{side.acpl:.0f}** сантипешек")
    counts = [f"{(QUALITY_RU[Quality(k)] + ' ' + QUALITY_SYMBOL[Quality(k)]).strip()}: {v}" for k, v in side.counts.items() if v]
    if counts:
        lines.append("- " + " · ".join(counts))
    for ph, acc in side.phase_accuracy.items():
        lines.append(f"- {PHASE_RU[ph]}: точность {acc:.0f}%, ошибок {side.phase_errors.get(ph, 0)}")
    lines.append("")

    brill = [m for m in review.moves_of(color) if m.quality in ("brilliant", "great")]
    if brill:
        lines.append("## Сильнейшие ходы")
        for m in brill:
            sym = QUALITY_SYMBOL[Quality(m.quality)]
            cont = _pv_text(m.move_number + (0 if m.is_white else 1), not m.is_white, m.reply_pv_san, 6)
            lines.append(f"- **{m.label}{sym}** — {QUALITY_RU[Quality(m.quality)]}: {', '.join(m.brilliancy)}.")
            if m.motifs:
                lines.append(f"  - Мотивы: {'; '.join(m.motifs)}")
            if cont:
                lines.append(f"  - Продолжение Stockfish: {cont}")
        lines.append("")

    moments = key_moments(review, color)
    lines.append("## Ключевые ошибки и почему лучший ход был лучше")
    if not moments:
        lines.append("Существенных ошибок нет — отличная партия!")
    for km in moments:
        m = km.move
        sym = QUALITY_SYMBOL[Quality(m.quality)]
        lines.append(f"### {m.label}{sym} — {QUALITY_RU[Quality(m.quality)]} ({PHASE_RU[m.phase]})")
        lines.append(
            f"Шансы на успех: {m.win_before:.0f}% → {m.win_after:.0f}% (оценка {m.eval_before} → {m.eval_after})."
        )
        if km.refutation:
            why = f" ({'; '.join(km.refutation_motifs)})" if km.refutation_motifs else ""
            lines.append(f"- Почему плохо: после хода у соперника есть ответ **{km.refutation}**{why}.")
        if m.best_san:
            pv = _pv_text(m.move_number, m.is_white, m.best_pv_san, 8)
            lines.append(f"- Лучше было **{m.best_san}** (оценка {m.best_eval}). Вариант Stockfish: {pv}")
            if m.best_motifs:
                lines.append(f"- Почему этот ход лучший: {'; '.join(m.best_motifs)}.")
            else:
                lines.append("- Почему этот ход лучший: сохраняет оценку позиции — тихое позиционное улучшение без тактических потерь.")
        if km.plan:
            lines.append(f"- План в этой позиции: {' '.join(km.plan)}")
        lines.append("")

    missed = missed_tactics(review, color)
    lines.append("## Упущенные тактические возможности")
    if not missed:
        lines.append("Упущенных тактических ударов не найдено.")
    for m in missed[:8]:
        kinds = ", ".join(KIND_RU.get(k, k) for k in m.best_motif_kinds)
        pv = _pv_text(m.move_number, m.is_white, m.best_pv_san, 6)
        lines.append(f"- **{m.label}** — вместо этого **{m.best_san}** ({kinds}): {pv}")
    lines.append("")

    lines.append("## План игры")
    plan_source = moments[0].move if moments else (review.moves_of(color)[len(review.moves_of(color)) // 2] if review.moves_of(color) else None)
    if plan_source is not None:
        hints = plan_hints(chess.Board(plan_source.fen_before), color)
        if hints:
            lines.append(f"В позиции после {plan_source.move_number}-го хода следовало придерживаться плана:")
            lines.extend(f"- {h}" for h in hints)
        else:
            lines.append("Позиция была сбалансированной: следовало улучшать расположение фигур и следить за тактикой.")
    lines.append("")

    lines.append("## Как улучшить игру")
    for ph, text in phase_advice(review, color).items():
        lines.append(f"- **{PHASE_RU[ph]}:** {text}")
    lines.append("")
    return "\n".join(lines)
