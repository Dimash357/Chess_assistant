"""AppController — связывает захват, распознавание, трекер, движок, разбор и хранилище."""

from __future__ import annotations

import io
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import chess
import chess.pgn
from PySide6.QtCore import QObject, QTimer, Signal

from .analysis.brilliant import evaluate_brilliancy
from .analysis.review import GameReview
from .analysis.tactics import KIND_RU, detect_motifs
from .config import Settings, app_data_dir, app_root, find_stockfish
from .core.tracker import GameTracker, TrackEvent
from .demo import DemoSource
from .engine.types import PositionAnalysis
from .storage.db import Database
from .training.openings import OpeningInfo, default_book
from .training.store import TrainingStore
from .ui.workers import CaptureWorker, EngineBridge, JudgeWorker, PuzzleWorker, ReviewWorker
from .vision.capture import ScreenCapture
from .vision.recognizer import BoardRecognizer, RecognitionResult

log = logging.getLogger(__name__)


@dataclass
class LineInfo:
    rank: int
    score_text: str
    white_pct: float
    san: list[str]
    motifs: list[str] = field(default_factory=list)
    brilliant: bool = False
    great: bool = False


class AppController(QObject):
    board_changed = Signal(object)  # chess.Board (позиция для отображения)
    analysis_changed = Signal(object, object)  # PositionAnalysis, list[LineInfo]
    recognition = Signal(object)  # RecognitionResult
    preview = Signal(object)
    status = Signal(str)
    capture_state = Signal(bool)
    fps = Signal(float)
    game_saved = Signal(int)
    review_started = Signal(int)
    review_progress = Signal(int, int)
    review_ready = Signal(int, object, str, str)  # game_id, GameReview, markdown, note
    review_failed = Signal(str)
    orientation_changed = Signal(bool)  # white_bottom
    mode_changed = Signal(str)
    calibration_done = Signal(str)
    puzzles_changed = Signal(int)  # добавлено задач
    puzzle_progress = Signal(str)
    move_judged = Signal(str, str, float, str)  # fen, uci, потеря шансов, лучший ход
    _infos_ready = Signal()

    def __init__(self, settings: Settings, data_dir: Path | None = None) -> None:
        super().__init__()
        self._shut_down = False
        self.settings = settings
        self.data_dir = data_dir or app_data_dir()
        self.db = Database(self.data_dir / "games.sqlite")
        self.training = TrainingStore(self.db)
        self.puzzle_worker: PuzzleWorker | None = None
        self._puzzle_queue: list[int] = []
        self._judges: set[JudgeWorker] = set()
        onnx = app_root() / "models" / "pieces.onnx"
        self.recognizer = BoardRecognizer(self.data_dir / "piece_sets", onnx, settings.capture.stable_frames)
        self.tracker = GameTracker()
        self.engine_path = find_stockfish(settings.engine.path)
        self.engine: EngineBridge | None = None
        self.capture: CaptureWorker | None = None
        self.review_worker: ReviewWorker | None = None
        self.exploration: chess.Board | None = None
        self.white_bottom = True
        self.current_game_id: int | None = None
        self._saved_moves = 0
        self._last_analysis: PositionAnalysis | None = None
        self._pending: tuple[dict, set] | None = None
        self._pending_timer = QTimer(self)
        self._pending_timer.setSingleShot(True)
        self._pending_timer.setInterval(350)
        self._pending_timer.timeout.connect(self._retry_pending)
        self._info_cache: dict[tuple[str, str], tuple[list[str], bool, bool]] = {}
        self._info_inflight: set[tuple[str, str]] = set()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tactics")
        self._infos_ready.connect(self._refresh_infos)
        self.calibration_done.connect(self.status.emit)
        self._executor.submit(default_book)  # база дебютов читается около секунды — заранее и в фоне
        if self.engine_path:
            self.settings.engine.path = self.engine_path
            self._start_engine()

    # ------------------------------------------------------------------ движок
    def _start_engine(self) -> None:
        assert self.engine_path
        self.engine = EngineBridge(self.engine_path, self.settings.engine)
        self.engine.result.connect(self._on_analysis)
        self.engine.error.connect(self.status.emit)
        self.engine.start()

    @property
    def engine_ready(self) -> bool:
        return self.engine is not None

    def apply_settings(self, settings: Settings) -> None:
        self.settings = settings
        path = find_stockfish(settings.engine.path)
        if path and path != self.engine_path:
            if self.engine:
                self.engine.stop()
            self.engine_path = path
            settings.engine.path = path
            self._start_engine()
        elif self.engine:
            self.engine.configure(settings.engine)
        self.recognizer.stabilizer.frames = settings.capture.stable_frames
        settings.save()
        self.set_mode(settings.mode)

    # ------------------------------------------------------------------ режимы
    @property
    def rated(self) -> bool:
        return self.settings.mode == "rated"

    def set_mode(self, mode: str) -> None:
        if mode not in ("training", "rated"):
            return
        self.settings.mode = mode
        self.mode_changed.emit(mode)
        if self.rated:
            if self.engine:
                self.engine.cancel()
            self.status.emit("Рейтинговая запись: подсказки скрыты до завершения партии")
        else:
            self.request_analysis()

    # ------------------------------------------------------------------ захват
    def start_capture(self, demo: bool = False, demo_interval: float = 1.6) -> None:
        self.stop_capture()
        if demo:
            source = DemoSource(interval=demo_interval, loop=False)
            region_is_board = False
        else:
            if self.settings.capture.region is None:
                self.status.emit("Сначала выберите область экрана с доской")
                return
            source = ScreenCapture(self.settings.capture.region, self.settings.capture.monitor)
            region_is_board = self.settings.capture.region_is_board
        self.recognizer.reset_location()
        self.recognizer.orientation_override = None
        self.recognizer.stabilizer.reset()
        self.capture = CaptureWorker(source, self.recognizer, self.settings.capture.fps, region_is_board)
        self.capture.recognized.connect(self._on_recognized)
        self.capture.preview.connect(self.preview.emit)
        self.capture.failed.connect(self.status.emit)
        self.capture.fps_changed.connect(self.fps.emit)
        self.capture.start()
        self.capture_state.emit(True)
        self.status.emit("Демо-режим: синтетическая доска" if demo else "Захват экрана запущен")

    def stop_capture(self) -> None:
        if self.capture is not None:
            self.capture.stop()
            self.capture.wait(3000)
            self.capture = None
            self.capture_state.emit(False)

    @property
    def capturing(self) -> bool:
        return self.capture is not None

    def _on_recognized(self, res: RecognitionResult) -> None:
        self.recognition.emit(res)
        if res.found and res.calibrated and res.white_bottom != self.white_bottom:
            self.white_bottom = res.white_bottom
            self.orientation_changed.emit(self.white_bottom)
        if self._pending is not None and dict(res.placement) == self._pending[0]:
            # расстановка та же, но подсветка могла смениться: фигуру отпустили на этом поле
            marks = set(res.last_move_squares)
            if marks != self._pending[1]:
                self._feed(self._pending[0], marks)
                return
        if not res.stable:
            return
        self._pending = None
        self._feed(dict(res.placement), set(res.last_move_squares))

    def _retry_pending(self) -> None:
        """Повторно подаёт трекеру необъяснённую стабильную позицию (для ресинхронизации)."""
        if self._pending is None or not self.capturing:
            return
        placement, lms = self._pending
        self._feed(placement, lms)

    def _feed(self, placement: dict, lms: set) -> None:
        had_moves = self.tracker.total_moves
        prev_segments = len(self.tracker.segments)
        prev_moves = self.tracker.moves
        prev_start = self.tracker.segments[-1].start_fen if self.tracker.segments else None
        r = self.tracker.update(placement, lms)
        if r.event == TrackEvent.PENDING:
            self._pending = (placement, lms)
            self._pending_timer.start()
        else:
            self._pending = None
        if r.event == TrackEvent.NEW_GAME:
            if had_moves >= 2 and prev_start is not None and not self._already_saved(len(prev_moves)):
                self._finish(prev_start, prev_moves, self._result_of(prev_start, prev_moves), auto=True)
            self._new_game_state()
            self.status.emit("Новая партия")
        elif r.event in (TrackEvent.SYNC, TrackEvent.RESYNC):
            if r.event == TrackEvent.RESYNC and prev_segments and len(prev_moves) >= 2 and prev_start:
                # сохраняем записанную часть, чтобы её можно было разобрать
                self._finish(prev_start, prev_moves, "*", auto=False)
            self.current_game_id = None
            self._saved_moves = 0
            self.status.emit(r.message)
        elif r.event == TrackEvent.MOVE:
            self.status.emit("Ход: " + ", ".join(r.san) if r.san else r.message)
        elif r.event in (TrackEvent.PENDING, TrackEvent.IGNORED):
            return
        if r.changed:
            self.exploration = None
            self._emit_board()
            if r.game_over:
                self.finish_game(auto=True)

    # ------------------------------------------------------------------ позиция / анализ
    def display_board(self) -> chess.Board:
        if self.exploration is not None:
            return self.exploration
        return self.tracker.board if self.tracker.board is not None else chess.Board()

    def _emit_board(self) -> None:
        self.board_changed.emit(self.display_board())
        self.request_analysis()

    def request_analysis(self) -> None:
        if self.engine is None:
            return
        board = self.display_board()
        if self.rated and self.exploration is None:
            self.engine.cancel()
            return
        self.engine.analyze(board)

    def _on_analysis(self, a: PositionAnalysis) -> None:
        board = self.display_board()
        if a.fen.split()[:4] != board.fen().split()[:4]:
            return  # устаревший результат
        if self.rated and self.exploration is None:
            return
        self._last_analysis = a
        self.analysis_changed.emit(a, self._line_infos(board, a))

    def _line_infos(self, board: chess.Board, a: PositionAnalysis) -> list[LineInfo]:
        out: list[LineInfo] = []
        if not a.lines:
            return out
        mover = board.turn
        best_win = a.lines[0].win_percent(mover)
        second_win = a.lines[1].win_percent(mover) if len(a.lines) > 1 else None
        def mate_of(l) -> int | None:  # noqa: ANN001
            m = l.score.pov(mover).mate()
            return m if m is not None and m > 0 else None

        for i, line in enumerate(a.lines):
            first = line.pv[0]
            # тяжёлые расчёты (SEE, мотивы, жертвы) выполняются в фоновом потоке один раз
            # на позицию и ход (после глубины 10), GUI-поток берёт готовое из кеша
            ckey = (a.key, first.uci())
            win = line.win_percent(mover)
            if ckey not in self._info_cache and ckey not in self._info_inflight and (a.depth >= 10 or a.final):
                self._info_inflight.add(ckey)
                params = dict(
                    win_before=best_win, win_after=win, best_win=best_win,
                    second_win=second_win if i == 0 else best_win, pv_after=tuple(line.pv[1:]), is_best=i == 0,
                    mate_in=mate_of(line), second_mate_in=mate_of(a.lines[1]) if len(a.lines) > 1 else None,
                    check_brilliancy=i == 0 or best_win - win <= 2,
                )
                self._executor.submit(self._compute_info, board.copy(stack=False), first, ckey, params)
            kinds, brilliant, great = self._info_cache.get(ckey, ([], False, False))
            mate = line.score.pov(mover).mate()
            tags = [KIND_RU.get(k, k) for k in kinds]
            if mate is not None and mate > 0:
                tags.insert(0, f"мат в {mate}")
            out.append(LineInfo(i + 1, line.white_text(), line.win_percent(chess.WHITE), line.san_pv(board, 10), tags, brilliant, great))
        return out

    def _compute_info(self, board: chess.Board, move: chess.Move, ckey: tuple[str, str], params: dict) -> None:
        """Фоновый поток: тактические мотивы и проверка на блестящий ход."""
        try:
            kinds = [m.kind for m in detect_motifs(board, move)]
            brilliant = great = False
            if params.pop("check_brilliancy"):
                rep = evaluate_brilliancy(board, move, **params)
                brilliant, great = rep.brilliant, rep.great
        except Exception:  # noqa: BLE001
            log.exception("Ошибка расчёта мотивов")
            kinds, brilliant, great = [], False, False
        if len(self._info_cache) > 5000:
            self._info_cache.clear()
        self._info_cache[ckey] = (kinds, brilliant, great)
        self._info_inflight.discard(ckey)
        self._infos_ready.emit()

    def _refresh_infos(self) -> None:
        a = self._last_analysis
        if a is None:
            return
        board = self.display_board()
        if a.fen.split()[:4] == board.fen().split()[:4] and not (self.rated and self.exploration is None):
            self.analysis_changed.emit(a, self._line_infos(board, a))

    # ------------------------------------------------------------------ интерактивная доска
    def user_move(self, move: chess.Move) -> None:
        if self.capturing and self.tracker.board is not None:
            base = self.exploration or self.tracker.board
            b = base.copy()
            b.push(move)
            self.exploration = b
            self.status.emit("Режим исследования: ход на доске не влияет на запись партии")
        else:
            if self.tracker.board is None:
                self.tracker.reset()
            self.tracker.push_move(move)
            self.exploration = None
        self._emit_board()
        if self.exploration is None and self.tracker.board is not None and self.tracker.board.is_game_over():
            self.finish_game(auto=True)

    def back_to_game(self) -> None:
        self.exploration = None
        self._emit_board()

    def undo(self) -> None:
        if self.exploration is not None and self.exploration.move_stack:
            self.exploration.pop()
        elif not self.capturing:
            self.tracker.undo()
        self._emit_board()

    def new_game(self) -> None:
        if self.tracker.total_moves >= 2 and self.tracker.segments and not self._already_saved(len(self.tracker.segments[-1].moves)):
            seg = self.tracker.segments[-1]
            self._finish(seg.start_fen, list(seg.moves), self.tracker.result(), auto=False)
        self.tracker.reset()
        self.recognizer.stabilizer.reset()
        self._new_game_state()
        self._emit_board()

    def _in_recognizer(self, fn) -> None:  # noqa: ANN001
        """Выполняет команду распознавателя в его потоке (или сразу, если захват не идёт)."""
        if self.capture is not None:
            self.capture.call(fn)
        else:
            fn()

    def set_position_fen(self, fen: str, calibrate: bool) -> str:
        board = chess.Board(fen)  # ValueError при неверном FEN
        if not board.is_valid():
            raise ValueError("позиция невозможна по правилам шахмат")
        if calibrate:
            placement, wb = board.piece_map(), self.white_bottom

            def run() -> None:
                ok = self.recognizer.calibrate_with_placement(placement, wb)
                self.calibration_done.emit(
                    "Калибровка выполнена: набор фигур сохранён" if ok
                    else "Калибровка не выполнена: заданный FEN не совпадает с доской на экране"
                )

            self._in_recognizer(run)
        self.tracker.set_fen(board.fen())
        self._new_game_state()
        self._emit_board()
        return "Калибровка по заданной позиции…" if calibrate else "Позиция установлена"

    def correct_fen_data(self, board: chess.Board) -> None:
        """Уточнение очереди хода, рокировок, en passant и счётчиков текущей позиции."""
        seg = self.tracker.segments[-1] if self.tracker.segments else None
        if seg is not None and len(seg.moves) >= 2 and not self._already_saved(len(seg.moves)):
            self._finish(seg.start_fen, list(seg.moves), "*", auto=False)
        self.tracker.correct_position(board)
        self._new_game_state()
        self._emit_board()
        self.status.emit("Данные FEN обновлены")

    def reset_calibration(self) -> None:
        self._in_recognizer(self.recognizer.reset_calibration)

    def flip(self) -> None:
        self.white_bottom = not self.white_bottom
        self.recognizer.orientation_override = self.white_bottom
        self.recognizer.stabilizer.reset()
        self.orientation_changed.emit(self.white_bottom)

    def toggle_turn(self) -> None:
        if self.tracker.board is None:
            return
        self.tracker.set_turn(not self.tracker.board.turn)
        self._emit_board()

    def load_pgn(self, text: str) -> tuple[str, list[chess.Move], dict[str, str]] | None:
        game = chess.pgn.read_game(io.StringIO(text))
        if game is None:
            return None
        board = game.board()
        start = board.fen()
        moves = list(game.mainline_moves())
        return start, moves, dict(game.headers)

    # ------------------------------------------------------------------ завершение и разбор
    def _new_game_state(self) -> None:
        self.current_game_id = None
        self._saved_moves = 0
        self.exploration = None

    @staticmethod
    def _result_of(start_fen: str, moves: list[chess.Move]) -> str:
        b = chess.Board(start_fen)
        for m in moves:
            b.push(m)
        return b.result(claim_draw=True) if b.is_game_over(claim_draw=True) else "*"

    def finish_game(self, auto: bool = False) -> None:
        if not self.tracker.segments:
            return
        seg = self.tracker.segments[-1]
        if len(seg.moves) < 2:
            self.status.emit("Слишком короткая партия для сохранения")
            return
        if self._already_saved(len(seg.moves)):
            return
        self._finish(seg.start_fen, list(seg.moves), self.tracker.result(), auto=auto)

    def _already_saved(self, n_moves: int) -> bool:
        return self.current_game_id is not None and self._saved_moves == n_moves

    def _headers(self, user_color: chess.Color) -> dict[str, str]:
        me, opp = self.settings.player_name or "Я", "Соперник"
        return {"White": me if user_color == chess.WHITE else opp, "Black": opp if user_color == chess.WHITE else me}

    def _finish(self, start_fen: str, moves: list[chess.Move], result: str, auto: bool) -> None:
        user_color = chess.WHITE if self.white_bottom else chess.BLACK
        headers = self._headers(user_color)
        b = chess.Board(start_fen)
        game = chess.pgn.Game()
        game.setup(b)
        node = game
        for m in moves:
            node = node.add_variation(m)
        game.headers.update(headers)
        game.headers["Event"] = "ChessVision AI"
        game.headers["Result"] = result
        pgn = str(game)
        gid = self.db.add_game(
            start_fen=start_fen,
            moves_uci=[m.uci() for m in moves],
            pgn=pgn,
            result=result,
            mode=self.settings.mode,
            white=headers["White"],
            black=headers["Black"],
            user_color="white" if user_color == chess.WHITE else "black",
        )
        self.current_game_id = gid
        self._saved_moves = len(moves)
        self.game_saved.emit(gid)
        self.status.emit(f"Партия сохранена (№{gid}, {len(moves)} полуходов, результат {result})")
        if self.rated and self.engine:
            self.request_analysis()
        if self.settings.auto_review or self.rated:
            self.review_game(gid)

    def review_game(self, game_id: int) -> None:
        row = self.db.get_game(game_id)
        if row is None:
            return
        if not self.engine_path:
            self.review_failed.emit("Stockfish не найден — укажите путь в настройках")
            return
        if self.review_worker is not None and self.review_worker.isRunning():
            self.review_worker.cancel()
            self.review_worker.wait(5000)
        self._stop_puzzles()  # разбор важнее: сборка задач продолжится после него
        moves = [chess.Move.from_uci(u) for u in row.moves_uci]
        color = chess.WHITE if row.user_color == "white" else chess.BLACK
        worker = ReviewWorker(
            self.settings.engine, self.engine_path, self.settings.llm, row.start_fen, moves, color,
            {"White": row.white, "Black": row.black}, row.result,
        )
        worker.progress.connect(self.review_progress.emit)
        worker.finished_ok.connect(lambda rv, md, note, gid=game_id: self._on_review_done(gid, rv, md, note))
        worker.failed.connect(self.review_failed.emit)
        worker.finished.connect(self._next_puzzles)
        self.review_worker = worker
        worker.start()
        self.review_started.emit(game_id)

    def _on_review_done(self, game_id: int, review: GameReview, md: str, note: str) -> None:
        row = self.db.get_game(game_id)
        if row is not None:
            self.db.save_review(game_id, review.to_dict(), row.user_color, md)
            self.build_puzzles([game_id])
        self.review_ready.emit(game_id, review, md, note)

    # ------------------------------------------------------------------ тренажёр
    @property
    def building_puzzles(self) -> bool:
        return self.puzzle_worker is not None and self.puzzle_worker.isRunning()

    def build_missing_puzzles(self) -> None:
        self.build_puzzles(self.training.unscanned_games())

    def build_puzzles(self, game_ids: list[int]) -> None:
        self._puzzle_queue += [g for g in game_ids if g not in self._puzzle_queue]
        self._next_puzzles()

    def _next_puzzles(self) -> None:
        reviewing = self.review_worker is not None and self.review_worker.isRunning()
        if not self._puzzle_queue or not self.engine_path or reviewing or self.building_puzzles or self._shut_down:
            return
        ids, self._puzzle_queue = self._puzzle_queue, []
        worker = PuzzleWorker(self.settings.engine, self.engine_path, self.db, self.training, ids)
        worker.progress.connect(self.puzzle_progress.emit)
        worker.added.connect(self._on_puzzles_added)
        worker.failed.connect(self.status.emit)
        worker.finished.connect(self._on_puzzles_finished)
        self.puzzle_worker = worker
        worker.start()

    def _on_puzzles_finished(self) -> None:
        if self._shut_down:  # сигнал потока может дойти уже после закрытия базы
            return
        self.puzzles_changed.emit(0)
        self._next_puzzles()

    def _on_puzzles_added(self, n: int) -> None:
        if self._shut_down:
            return
        if n:
            self.status.emit(f"Новых задач в тренажёре: {n}")
        self.puzzles_changed.emit(n)

    def _stop_puzzles(self) -> None:
        worker = self.puzzle_worker
        if worker is None or not worker.isRunning():
            return
        worker.cancel()
        worker.wait(10000)
        done = set(worker.game_ids) - set(self.training.unscanned_games())
        self._puzzle_queue = [g for g in worker.game_ids if g not in done] + self._puzzle_queue

    def judge_move(self, board: chess.Board, move: chess.Move) -> None:
        if not self.engine_path:
            return
        worker = JudgeWorker(self.engine_path, board, move)
        worker.judged.connect(self.move_judged.emit)
        worker.finished.connect(lambda: self._judges.discard(worker))
        self._judges.add(worker)
        worker.start()

    def opening_info(self) -> OpeningInfo | None:
        """Дебют текущей партии; None — база ещё загружается или партия записана не с начала."""
        if not default_book.cache_info().currsize or not self.tracker.segments:
            return None
        seg = self.tracker.segments[-1]
        return default_book().classify(seg.moves, seg.start_fen)

    def import_pgn_game(self, text: str, user_color: str | None = None) -> int | None:
        parsed = self.load_pgn(text)
        if parsed is None:
            return None
        start, moves, headers = parsed
        if not moves:
            return None
        me = self.settings.player_name
        color = user_color or ("black" if headers.get("Black") == me else "white")
        gid = self.db.add_game(
            start_fen=start, moves_uci=[m.uci() for m in moves], pgn=text.strip(), result=headers.get("Result", "*"),
            mode="import", white=headers.get("White", "?"), black=headers.get("Black", "?"), user_color=color,
        )
        self.game_saved.emit(gid)
        return gid

    # ------------------------------------------------------------------ завершение работы
    def shutdown(self) -> None:
        if self._shut_down:
            return
        self._shut_down = True
        self.stop_capture()
        if self.review_worker is not None and self.review_worker.isRunning():
            self.review_worker.cancel()
            self.review_worker.wait(5000)
        if self.engine is not None:
            self.engine.stop()
        self._stop_puzzles()
        for judge in list(self._judges):
            judge.wait(5000)
        self._executor.shutdown(wait=False, cancel_futures=True)
        try:
            self.settings.save()
        except OSError:
            pass
        self.db.close()
