"""Слабые стороны игрока по разобранным партиям.

Главная мера — сколько шансов на победу игрок теряет на партию из-за ошибок данного вида: она
сравнима между темами и учитывает и частоту, и тяжесть. Пока данных мало, выводы не делаются.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import chess

from ..analysis.classify import PHASE_RU
from ..analysis.report import TACTICAL_KINDS
from ..analysis.review import GameReview, MoveReview
from ..analysis.tactics import KIND_RU, detect_motifs
from ..storage.db import Database
from .openings import OpeningBook, name_ru

MIN_GAMES = 3  # меньше — только «мало данных»
MIN_EVENTS = 3  # сколько ошибок одного вида нужно, чтобы назвать их слабостью
LOSS = 5.0  # потеря шансов, с которой ход считается ошибкой

ADVICE = {
    "mate": "Перед каждым ходом проверяйте все шахи: мат в один-два хода чаще всего начинается с шаха.",
    "fork": "Ищите поля, с которых конь, пешка или ферзь нападают сразу на две фигуры.",
    "pin": "Проверяйте линии и диагонали, на которых за фигурой соперника стоит король или ферзь.",
    "skewer": "Ищите линии, где ценная фигура соперника закрывает другую.",
    "discovered": "Смотрите, какая ваша фигура откроется, если отойдёт стоящая перед ней.",
    "wins_material": "Перед ходом просматривайте все взятия: что висит и что защищено недостаточно.",
    "mate_threat": "Ищите ходы, создающие угрозу мата: на них соперник обязан отвечать.",
    "sacrifice": "Если у соперника открыт король, считайте и варианты с жертвой.",
    "promotion": "Следите за проходными пешками: до превращения часто ближе, чем кажется.",
    "double_check": "На двойной шах король обязан уходить — ищите его при вскрытых линиях.",
    "defense": "Перед каждым ходом спрашивайте себя: что сделает соперник? Проверьте его шахи, взятия и угрозы.",
    "opening": "Потренируйте свои дебюты на вкладке «Дебюты» и разберите первые ошибки в партиях.",
    "middlegame": "Больше решайте задачи из своих партий и ищите план по пешечной структуре.",
    "endgame": "Повторите пешечные и ладейные окончания: активный король, проходные, ладья позади пешки.",
    "white": "Сравните дебюты белыми с партиями чёрными: возможно, стоит упростить репертуар.",
    "black": "Сравните дебюты чёрными с партиями белыми: возможно, стоит выбрать более надёжную защиту.",
}


@dataclass
class Weakness:
    key: str
    group: str  # тактика | защита | фаза | цвет | дебют
    title: str
    lost: float  # потеряно шансов на партию, процентные пункты
    events: int
    detail: str
    advice: str = ""
    theme: str = ""  # тема задач для тренировки
    opening: str = ""  # дебют для тренировки


@dataclass
class OpeningRecord:
    name: str
    color: str
    games: int = 0
    score: float = 0.0  # очки
    finished: int = 0
    accuracy: list[float] = field(default_factory=list)
    lost: float = 0.0

    @property
    def ru(self) -> str:
        return name_ru(self.name)


@dataclass
class Profile:
    games: int = 0
    weaknesses: list[Weakness] = field(default_factory=list)
    strengths: list[str] = field(default_factory=list)
    openings: list[OpeningRecord] = field(default_factory=list)
    trend: list[tuple[str, float, float]] = field(default_factory=list)  # показатель, раньше, сейчас
    trend_games: int = 0  # сколько партий в каждой половине сравнения

    @property
    def enough(self) -> bool:
        return self.games >= MIN_GAMES


def punished_by(m: MoveReview) -> list[str]:
    """Чем соперник наказывал ход — мотивы его лучшего ответа."""
    if not m.reply_pv_san:
        return []
    board = chess.Board(m.fen_before)
    board.push_uci(m.uci)
    try:
        reply = board.parse_san(m.reply_pv_san[0])
    except ValueError:
        return []
    return [x.kind for x in detect_motifs(board, reply) if x.kind in TACTICAL_KINDS]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def build_profile(games: Iterable[tuple[GameReview, chess.Color, str]], book: OpeningBook | None = None) -> Profile:
    """``games`` — (разбор, цвет игрока, результат), от старых к новым."""
    data = list(games)
    n = len(data)
    p = Profile(games=n)
    missed: dict[str, list[float]] = {}
    found: dict[str, int] = {}
    defense: list[float] = []
    phase_loss: dict[str, list[float]] = {}
    phase_moves: dict[str, int] = {}
    color_acc: dict[str, list[float]] = {"white": [], "black": []}
    records: dict[tuple[str, str], OpeningRecord] = {}
    per_game: list[tuple[float, float, float]] = []  # точность, зевки, потерянные шансы

    for review, color, result in data:
        side = review.side(color)
        cname = "white" if color else "black"
        moves = review.moves_of(color)
        color_acc[cname].append(side.accuracy)
        total = 0.0
        for m in moves:
            phase_moves[m.phase] = phase_moves.get(m.phase, 0) + 1
            if m.win_loss < LOSS:
                for k in TACTICAL_KINDS.intersection(m.motif_kinds):
                    found[k] = found.get(k, 0) + 1
                continue
            total += m.win_loss
            phase_loss.setdefault(m.phase, []).append(m.win_loss)
            kinds = TACTICAL_KINDS.intersection(m.best_motif_kinds)
            for k in kinds:
                missed.setdefault(k, []).append(m.win_loss)
            if not kinds and punished_by(m):
                defense.append(m.win_loss)
        per_game.append((side.accuracy, float(side.counts.get("blunder", 0)), total))
        info = book.classify([m.uci for m in review.moves], review.start_fen) if book else None
        if info and info.opening:
            rec = records.setdefault((info.opening.family, cname), OpeningRecord(info.opening.family, cname))
            rec.games += 1
            rec.accuracy.append(side.accuracy)
            rec.lost += sum(m.win_loss for m in moves if m.phase == "opening" and m.win_loss >= LOSS)
            if result in ("1-0", "0-1", "1/2-1/2"):
                rec.finished += 1
                rec.score += 0.5 if result == "1/2-1/2" else float((result == "1-0") == bool(color))

    p.openings = sorted(records.values(), key=lambda r: (-r.games, r.name))
    if not p.enough:
        return p

    def weak(key: str, group: str, title: str, lost: float, events: int, detail: str, theme: str = "", opening: str = "") -> None:
        advice = ADVICE["opening"] if group == "дебют" else ADVICE.get(key, "")
        p.weaknesses.append(Weakness(key, group, title, round(lost, 1), events, detail, advice, theme, opening))

    for k, losses in missed.items():
        if len(losses) >= MIN_EVENTS:
            chances = len(losses) + found.get(k, 0)
            detail = f"упущено {len(losses)} из {chances} возможностей"
            weak(k, "тактика", f"Упускаете: {KIND_RU.get(k, k)}", sum(losses) / n, len(losses), detail, theme=k)
    if len(defense) >= MIN_EVENTS:
        detail = f"таких ошибок {len(defense)} за {n} партий"
        weak("defense", "защита", "Не замечаете ответный удар соперника", sum(defense) / n, len(defense), detail, theme="defense")

    rates = {ph: 10 * sum(phase_loss.get(ph, [])) / moves for ph, moves in phase_moves.items() if moves >= 15}
    if len(rates) >= 2:
        worst, best = max(rates, key=lambda ph: rates[ph]), min(rates, key=lambda ph: rates[ph])
        rest = _mean([v for ph, v in rates.items() if ph != worst])
        events = phase_loss.get(worst, [])
        if len(events) >= MIN_EVENTS and rates[worst] > 1.3 * rest:
            detail = f"на 10 ходов теряется {rates[worst]:.0f}% шансов, в остальных фазах — {rest:.0f}%"
            weak(worst, "фаза", f"Слабее всего: {PHASE_RU[worst].lower()}", sum(events) / n, len(events), detail)
            p.strengths.append(f"{PHASE_RU[best]}: здесь вы теряете меньше всего")

    wa, ba = color_acc["white"], color_acc["black"]
    if len(wa) >= MIN_GAMES and len(ba) >= MIN_GAMES and abs(_mean(wa) - _mean(ba)) >= 4:
        key, name, worse = ("white", "белыми", wa) if _mean(wa) < _mean(ba) else ("black", "чёрными", ba)
        detail = f"точность белыми {_mean(wa):.0f}%, чёрными {_mean(ba):.0f}%"
        weak(key, "цвет", f"Играете {name} слабее", abs(_mean(wa) - _mean(ba)), len(worse), detail)
    for r in p.openings:
        if r.games >= MIN_GAMES and r.lost / r.games >= 10:
            title = f"{r.ru} ({'белыми' if r.color == 'white' else 'чёрными'})"
            detail = f"партий: {r.games}, в дебюте теряется {r.lost / r.games:.0f}% шансов за партию"
            weak(f"{r.name}/{r.color}", "дебют", title, r.lost / r.games, r.games, detail, opening=r.name)
    for k, hits in sorted(found.items(), key=lambda kv: -kv[1]):
        chances = hits + len(missed.get(k, []))
        if hits >= 5 and hits / chances >= 0.8:
            p.strengths.append(f"{KIND_RU.get(k, k).capitalize()}: находите {hits} из {chances}")
    p.weaknesses.sort(key=lambda w: -w.lost)

    half = min(10, n // 2)
    if half >= MIN_GAMES:
        p.trend_games = half
        old, new = per_game[-2 * half : -half], per_game[-half:]
        for i, title in enumerate(("Точность, %", "Зевков на партию", "Потеряно шансов на партию, %")):
            p.trend.append((title, _mean([g[i] for g in old]), _mean([g[i] for g in new])))
    return p


def load_profile(db: Database, book: OpeningBook | None = None, limit: int = 100) -> Profile:
    rows = [g for g in db.list_games(limit) if g.reviewed]
    return build_profile([(GameReview.from_dict(g.review()), g.user_color == "white", g.result) for g in reversed(rows)], book)
