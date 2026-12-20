"""GameTracker — восстановление полной партии из последовательности расстановок.

Почему это нужно: одно изображение доски не содержит очереди хода, прав рокировки,
поля en passant и счётчиков. Трекер хранит настоящий ``chess.Board`` и на каждую
новую стабильную расстановку подбирает легальный ход (или цепочку из двух ходов,
если кадр был пропущен), который к ней приводит. Так все параметры FEN
вычисляются по правилам, а история пригодна для PGN.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

import chess
import chess.pgn

from .position import (
    INITIAL_PLACEMENT,
    Placement,
    diff_squares,
    infer_ep_square,
    is_initial,
    is_plausible,
    mover_color_from_diff,
)

from .sync import SyncInfo, infer_position

log = logging.getLogger(__name__)

HOLD_SECONDS = 20.0  # сколько ждать, если картина похожа на фигуру «в руке», а не на новую позицию
MAX_TAKEBACK = 4  # полуходов; больше — скорее другая партия
PROMOTION_PIECES = {chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT}


class TrackEvent(str, Enum):
    NONE = "none"  # расстановка не изменилась
    MOVE = "move"  # распознан один или несколько ходов
    NEW_GAME = "new_game"  # обнаружена начальная позиция — новая партия
    SYNC = "sync"  # первая синхронизация с позицией из середины партии
    RESYNC = "resync"  # потеря синхронизации, позиция восстановлена
    PENDING = "pending"  # изменение не объяснено ходом, ждём подтверждения
    IGNORED = "ignored"  # неправдоподобная расстановка (ошибка распознавания)


@dataclass
class TrackResult:
    event: TrackEvent
    moves: list[chess.Move] = field(default_factory=list)
    san: list[str] = field(default_factory=list)
    message: str = ""
    game_over: bool = False

    @property
    def changed(self) -> bool:
        return self.event in (TrackEvent.MOVE, TrackEvent.NEW_GAME, TrackEvent.SYNC, TrackEvent.RESYNC)


@dataclass
class Segment:
    """Отрезок партии от известной стартовой позиции (после ресинхронизации начинается новый)."""

    start_fen: str
    moves: list[chess.Move] = field(default_factory=list)


class GameTracker:
    def __init__(self, resync_after: int = 3, noise_tolerance: int = 1) -> None:
        self.resync_after = resync_after
        self.noise_tolerance = noise_tolerance
        self.board: chess.Board | None = None
        self.segments: list[Segment] = []
        self.started_at = datetime.now()
        self._pending: Placement | None = None
        self._pending_count = 0
        self._hold_since: float | None = None
        self.sync_info: SyncInfo | None = None  # None — партия отслежена с начала или задана вручную

    # ------------------------------------------------------------------ состояние
    @property
    def synced(self) -> bool:
        return self.board is not None

    def reset(self, board: chess.Board | None = None) -> None:
        self.board = board.copy(stack=False) if board is not None else chess.Board()
        self.segments = [Segment(self.board.fen())]
        self.started_at = datetime.now()
        self.sync_info = None
        self._clear_pending()

    def correct_position(self, board: chess.Board) -> None:
        """Уточняет данные FEN (ход, рокировки, en passant, счётчики) текущей позиции.

        Уже записанные ходы остаются в предыдущем отрезке партии.
        """
        if self.board is None or not self.segments or not self.segments[-1].moves:
            self.reset(board)
            return
        self.board = board.copy(stack=False)
        self.segments.append(Segment(self.board.fen()))
        self.sync_info = None
        self._clear_pending()

    def set_fen(self, fen: str) -> None:
        self.reset(chess.Board(fen))

    def set_turn(self, color: chess.Color) -> None:
        """Ручная коррекция очереди хода (например, после синхронизации с середины партии)."""
        if self.board is None or self.board.turn == color:
            return
        b = self.board.copy(stack=False)
        b.turn = color
        b.ep_square = None
        self.reset(b)

    def push_move(self, move: chess.Move) -> str:
        """Ход, сделанный вручную на интерактивной доске."""
        assert self.board is not None
        san = self.board.san(move)
        self._push(move)
        return san

    def undo(self) -> bool:
        if self.board is None or not self.board.move_stack or not self.segments[-1].moves:
            return False
        self.board.pop()
        self.segments[-1].moves.pop()
        return True

    @property
    def moves(self) -> list[chess.Move]:
        return list(self.segments[-1].moves) if self.segments else []

    @property
    def total_moves(self) -> int:
        return sum(len(s.moves) for s in self.segments)

    # ------------------------------------------------------------------ основной метод
    def update(self, placement: Placement, last_move_squares: set[chess.Square] | None = None) -> TrackResult:
        ok, reason = is_plausible(placement)
        if not ok:
            return TrackResult(TrackEvent.IGNORED, message=reason)

        if self.board is None:
            return self._initial_sync(placement, last_move_squares)

        current = self.board.piece_map()
        if placement == current:
            self._clear_pending()
            return TrackResult(TrackEvent.NONE)

        if is_initial(placement):
            self.reset()
            return TrackResult(TrackEvent.NEW_GAME, message="Новая партия")

        changed = diff_squares(current, placement)
        marks = last_move_squares or set()

        # 0) любой ход ставит фигуру на новое поле. Если фигур только убавилось, одна из них
        #    сейчас «в руке» или закрыта окном — это не новая позиция
        if all(sq not in placement for sq in changed):
            return self._wait(placement, marks, changed, hold=True)

        # 1) один ход
        exact, near = self._match_single(placement)
        if exact is not None:
            if self._contradicts(self.board, exact, marks):  # фигура висит над полем, ход ещё не сделан
                return self._wait(placement, marks, changed, hold=self._still_previous(marks), move=exact)
            return self._apply([exact])
        # 1b) сразу после подключения очередь хода могла быть лишь предположена:
        #     если ход легален для другой стороны — исправляем её
        flipped = self._match_flipped_turn(placement)
        if flipped is not None:
            return flipped
        # 2) пропущенный кадр — два хода подряд
        pair = self._match_double(placement)
        if pair is not None and marks and self._last_agrees(pair, marks):
            return self._apply(pair)
        # 2a) ход взят назад либо за ход было принято зависание фигуры над полем
        rewound = self._match_rewind(placement, marks)
        if rewound is not None:
            return rewound
        if pair is not None:
            if marks and self._last_agrees(pair[:1], marks):  # второй ход ещё «в руке»
                return self._apply(pair[:1])
            return self._apply(pair)
        # 2b) пропущено несколько кадров — цепочка до 4 полуходов (поиск с отсечением)
        path = self._match_path(placement, changed, max_depth=4)
        if path is not None:
            return self._apply(path)
        # 3) шум распознавания на одном поле, но ход очевиден
        if near is not None and len(changed) >= 3:
            log.debug("Ход %s принят с учётом шума распознавания", near.uci())
            return self._apply([near])

        # 4) ждём, вдруг это анимация / промежуточный кадр; иначе ресинхронизация
        return self._wait(placement, marks, changed, hold=self._in_hand(placement, changed))

    def _wait(
        self,
        placement: Placement,
        last_move_squares: set[chess.Square],
        changed: set[chess.Square],
        hold: bool,
        move: chess.Move | None = None,
    ) -> TrackResult:
        """Откладывает решение. ``hold`` — ждать долго: фигуру, вероятно, держат мышью."""
        if self._pending is not None and placement == self._pending:
            self._pending_count += 1
        else:
            self._pending = dict(placement)
            self._pending_count = 1
        now = time.monotonic()
        if not hold:
            self._hold_since = None
        elif self._hold_since is None:
            self._hold_since = now
        ready = now - self._hold_since >= HOLD_SECONDS if hold and self._hold_since is not None else True
        if ready and self._pending_count >= self.resync_after:
            if move is not None:
                return self._apply([move])
            return self._resync(placement, last_move_squares)
        return TrackResult(TrackEvent.PENDING, message=f"Изменение не объяснено ходом ({len(changed)} полей)")

    # ------------------------------------------------------------------ PGN
    def pgn(self, headers: dict[str, str] | None = None, comments: dict[int, str] | None = None) -> str:
        if not self.segments:
            return ""
        seg = self.segments[-1]
        board = chess.Board(seg.start_fen)
        game = chess.pgn.Game()
        game.setup(board)
        game.headers["Event"] = "ChessVision AI"
        game.headers["Date"] = self.started_at.strftime("%Y.%m.%d")
        node: chess.pgn.GameNode = game
        for i, mv in enumerate(seg.moves):
            node = node.add_variation(mv)
            if comments and i in comments:
                node.comment = comments[i]
            board.push(mv)
        if board.is_game_over():
            game.headers["Result"] = board.result()
        for k, v in (headers or {}).items():
            game.headers[k] = v
        exporter = chess.pgn.StringExporter(headers=True, variations=True, comments=True)
        return game.accept(exporter)

    def result(self) -> str:
        if self.board is None:
            return "*"
        return self.board.result(claim_draw=True) if self.board.is_game_over(claim_draw=True) else "*"

    # ------------------------------------------------------------------ внутреннее
    def _clear_pending(self) -> None:
        self._pending = None
        self._pending_count = 0
        self._hold_since = None

    def _push(self, move: chess.Move) -> None:
        assert self.board is not None
        self.board.push(move)
        self.segments[-1].moves.append(move)

    def _apply(self, moves: list[chess.Move]) -> TrackResult:
        assert self.board is not None
        sans: list[str] = []
        for mv in moves:
            sans.append(self.board.san(mv))
            self._push(mv)
        self._clear_pending()
        return TrackResult(TrackEvent.MOVE, moves=moves, san=sans, game_over=self.board.is_game_over())

    # ------------------------------------------------------------------ перетаскивание и возврат хода
    @staticmethod
    def _contradicts(board: chess.Board, move: chess.Move, marks: set[chess.Square]) -> bool:
        """Подсветка последнего хода есть, но она не от этого хода."""
        if not marks or move.from_square in marks and move.to_square in marks:
            return False
        if board.is_castling(move):  # сайты подсвечивают и поле короля, и поле ладьи
            rank = chess.square_rank(move.from_square)
            corner = chess.square(7 if chess.square_file(move.to_square) > 4 else 0, rank)
            return not (move.from_square in marks and corner in marks)
        return True

    def _last_agrees(self, moves: list[chess.Move], marks: set[chess.Square]) -> bool:
        assert self.board is not None
        board = self.board.copy(stack=False)
        for mv in moves[:-1]:
            board.push(mv)
        return not self._contradicts(board, moves[-1], marks)

    def _still_previous(self, marks: set[chess.Square]) -> bool:
        """Подсвечен ход, который уже записан последним."""
        assert self.board is not None
        if not self.board.move_stack:
            return False
        last = self.board.peek()
        return last.from_square in marks and last.to_square in marks

    def _match_rewind(self, placement: Placement, marks: set[chess.Square]) -> TrackResult | None:
        assert self.board is not None
        seg = self.segments[-1]
        board = self.board.copy()
        for back in range(1, min(MAX_TAKEBACK, len(seg.moves)) + 1):
            board.pop()
            if board.piece_map() == placement:
                return self._rewind(back, None)
            if back == 1:  # вместо записанного хода на доске другой ход той же стороны
                for mv in board.legal_moves:
                    board.push(mv)
                    same = board.piece_map() == placement
                    board.pop()
                    if same and not self._contradicts(board, mv, marks):
                        return self._rewind(1, mv)
        return None

    def _rewind(self, back: int, replacement: chess.Move | None) -> TrackResult:
        assert self.board is not None
        for _ in range(back):
            self.board.pop()
            self.segments[-1].moves.pop()
        log.info("Запись исправлена: снято полуходов %d, вместо них %s", back, replacement)
        if replacement is not None:
            return self._apply([replacement])
        self._clear_pending()
        return TrackResult(TrackEvent.MOVE, message="Ход взят назад")

    def _in_hand(self, placement: Placement, changed: set[chess.Square]) -> bool:
        """Одна фигура временно не на месте, а остальная доска прежняя, либо открыт выбор превращения."""
        assert self.board is not None
        current = self.board.piece_map()
        if len(changed) == 2:
            for src, dst in (tuple(changed), tuple(changed)[::-1]):
                piece = current.get(src)
                if piece is not None and src not in placement and placement.get(dst) == piece:
                    other = self.board.copy(stack=False)
                    other.turn = piece.color
                    # ход возможен для этой стороны — значит, ошибочна очередь хода, а не картинка
                    return not any(m.from_square == src and m.to_square == dst for m in other.pseudo_legal_moves)
        for color, last, step in ((chess.WHITE, 7, -1), (chess.BLACK, 0, 1)):
            for sq in self.board.pieces(chess.PAWN, color):
                if chess.square_rank(sq) != last + step:
                    continue
                for file in range(max(0, chess.square_file(sq) - 1), min(7, chess.square_file(sq) + 1) + 1):
                    menu = {chess.square(file, last + step * i) for i in range(4)}
                    shown = {placement[s].piece_type for s in menu & changed if s in placement and placement[s].color == color}
                    if changed <= menu | {sq} and len(shown & PROMOTION_PIECES) >= 3:
                        return True
        return False

    def _match_single(self, placement: Placement) -> tuple[chess.Move | None, chess.Move | None]:
        """Возвращает (точное совпадение, единственный ход с расхождением ≤ noise_tolerance)."""
        assert self.board is not None
        best_d = 99
        best: list[chess.Move] = []
        exact: list[chess.Move] = []
        for mv in self.board.legal_moves:
            self.board.push(mv)
            d = len(diff_squares(self.board.piece_map(), placement))
            self.board.pop()
            if d == 0:
                exact.append(mv)
            if d < best_d:
                best_d, best = d, [mv]
            elif d == best_d:
                best.append(mv)
        if exact:
            # несколько точных совпадений возможны только при превращении — предпочитаем ферзя
            exact.sort(key=lambda m: 0 if m.promotion in (None, chess.QUEEN) else 1)
            return exact[0], None
        near = best[0] if best_d <= self.noise_tolerance and len(best) == 1 else None
        return None, near

    def _match_double(self, placement: Placement) -> list[chess.Move] | None:
        assert self.board is not None
        found: list[list[chess.Move]] = []
        for m1 in list(self.board.legal_moves):
            self.board.push(m1)
            for m2 in self.board.legal_moves:
                self.board.push(m2)
                if self.board.piece_map() == placement:
                    found.append([m1, m2])
                self.board.pop()
            self.board.pop()
            if len(found) > 1:
                break
        return found[0] if len(found) == 1 else None

    def _match_path(
        self, placement: Placement, changed: set[chess.Square], max_depth: int = 4, node_limit: int = 20000
    ) -> list[chess.Move] | None:
        """Кратчайшая цепочка легальных ходов (3..max_depth), приводящая к расстановке.

        Отсечения: каждый ход начинается или заканчивается на изменившемся поле;
        один ход меняет не более 4 полей, поэтому при большой разнице ветка обрезается.
        """
        assert self.board is not None
        board = self.board.copy(stack=False)
        target_occ = {sq for sq in placement}
        nodes = 0

        def dfs(depth_left: int, path: list[chess.Move]) -> list[chess.Move] | None:
            nonlocal nodes
            nodes += 1
            if nodes > node_limit:
                return None
            pm = board.piece_map()
            d = diff_squares(pm, placement)
            if not d:
                return list(path)
            if depth_left == 0 or len(d) > 4 * depth_left:
                return None
            for mv in board.legal_moves:
                if mv.from_square not in changed and mv.to_square not in changed:
                    continue
                # не уводим фигуру с поля, где она должна стоять в итоге, без причины
                if mv.from_square not in changed and mv.from_square in target_occ and pm.get(mv.from_square) == placement.get(mv.from_square):
                    continue
                board.push(mv)
                path.append(mv)
                found = dfs(depth_left - 1, path)
                path.pop()
                board.pop()
                if found is not None:
                    return found
            return None

        for depth in range(3, max_depth + 1):
            nodes = 0
            res = dfs(depth, [])
            if res is not None:
                return res
        return None

    def _match_flipped_turn(self, placement: Placement) -> TrackResult | None:
        info = self.sync_info
        if self.board is None or info is None or info.turn_certain or self.segments[-1].moves:
            return None
        original = self.board
        other = original.copy(stack=False)
        other.turn = not other.turn
        other.ep_square = None
        if not other.is_valid():
            return None
        self.board = other
        exact, _ = self._match_single(placement)
        if exact is None:
            self.board = original
            return None
        self.segments[-1] = Segment(other.fen())
        info.turn_source, info.turn_certain = "исправлено по первому ходу", True
        log.info("Очередь хода исправлена по первому ходу: %s", exact.uci())
        return self._apply([exact])

    def _initial_sync(self, placement: Placement, last_move_squares: set[chess.Square] | None) -> TrackResult:
        if is_initial(placement):
            self.reset()
            return TrackResult(TrackEvent.NEW_GAME, message="Новая партия")
        try:
            board, info = infer_position(placement, last_move_squares)
        except ValueError as exc:
            return TrackResult(TrackEvent.IGNORED, message=str(exc))
        opening = self._from_start(placement, board.turn if info.turn_certain else None)
        if opening is not None:
            return opening
        self.reset(board)
        self.sync_info = info
        log.info("Подключение к партии: %s", board.fen())
        return TrackResult(TrackEvent.SYNC, message="Подключение к партии: " + info.summary(board))

    def _from_start(self, placement: Placement, turn: chess.Color | None) -> TrackResult | None:
        """Подключились на первом-втором полуходе: партия восстанавливается целиком."""
        if len(diff_squares(INITIAL_PLACEMENT, placement)) > 6:
            return None
        saved = self.board, self.segments, self.started_at, self.sync_info
        self.reset()
        single, _ = self._match_single(placement)
        moves = [single] if single is not None else self._match_double(placement)
        if moves and (turn is None or turn == (len(moves) % 2 == 0)):
            return self._apply(moves)
        self.board, self.segments, self.started_at, self.sync_info = saved
        return None

    def _resync(self, placement: Placement, last_move_squares: set[chess.Square] | None) -> TrackResult:
        assert self.board is not None
        before, prev = self.board.piece_map(), self.board
        if self._other_game(before, placement):  # прежние права рокировки и номер хода ни при чём
            self._clear_pending()
            board, info = self._try_infer(placement, last_move_squares, None, chess.WHITE, None)
            sure = isinstance(info, SyncInfo) and info.turn_certain and board is not None
            opening = self._from_start(placement, board.turn if sure else None)
            if opening is not None:  # новая партия, первый ход которой уже сделан
                opening.event = TrackEvent.NEW_GAME
                opening.message = "Новая партия"
                return opening
            return self._restart(board, info)
        mover = mover_color_from_diff(before, placement)
        turn, source = (not mover, "предположение по изменившимся фигурам") if mover is not None else (not prev.turn, None)
        return self._restart(*self._try_infer(placement, last_move_squares, prev, turn, source))

    @staticmethod
    def _other_game(before: Placement, after: Placement) -> bool:
        """В одной партии фигур и пешек не прибавляется."""
        for color in chess.COLORS:
            total = [sum(p.color == color for p in x.values()) for x in (before, after)]
            pawns = [sum(p == chess.Piece(chess.PAWN, color) for p in x.values()) for x in (before, after)]
            if total[1] > total[0] or pawns[1] > pawns[0]:
                return True
        return len(diff_squares(before, after)) > 28

    def _try_infer(self, placement, highlighted, prev, turn, source):  # noqa: ANN001, ANN202
        extra = {"default_source": source} if source else {}
        try:
            board, info = infer_position(placement, highlighted, prev, turn, **extra)
        except ValueError as exc:
            return None, str(exc)
        if board.ep_square is None and prev is not None:
            ep = infer_ep_square(prev.piece_map(), placement)
            if ep is not None and chess.square_rank(ep) == (5 if board.turn else 2):
                board.ep_square = ep
                info.ep_source = "двойной ход пешки"
        return board, info

    def _restart(self, board: chess.Board | None, info: SyncInfo | str) -> TrackResult:
        self._clear_pending()
        if board is None or isinstance(info, str):
            return TrackResult(TrackEvent.IGNORED, message=str(info))
        self.board = board
        self.segments.append(Segment(board.fen()))
        self.sync_info = info
        log.info("Ресинхронизация: %s", board.fen())
        return TrackResult(TrackEvent.RESYNC, message="Синхронизация восстановлена: " + info.summary(board))
