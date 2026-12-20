"""Фоновые потоки Qt: захват+распознавание, мост к движку, разбор партии."""

from __future__ import annotations

import logging
import queue
import time
from collections.abc import Callable
from typing import Protocol

import chess
import chess.engine
import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

from ..analysis.review import GameReview, GameReviewer, ReviewCancelled
from ..config import EngineSettings, LLMSettings
from ..engine.service import EngineService, analyse_sync, open_engine
from ..engine.types import PositionAnalysis
from ..llm.coach import Coach
from ..llm.providers import LLMError, make_provider
from ..storage.db import Database
from ..training.openings import default_book
from ..training.puzzles import PuzzleBuilder
from ..training.store import TrainingStore
from ..vision.recognizer import BoardRecognizer

log = logging.getLogger(__name__)


class FrameSource(Protocol):
    def grab(self) -> np.ndarray: ...

    def close(self) -> None: ...


class CaptureWorker(QThread):
    """Цикл: кадр → распознавание. Команды к распознавателю выполняются в этом же потоке."""

    recognized = Signal(object)  # RecognitionResult
    preview = Signal(object)  # np.ndarray (кадр доски или весь кадр)
    failed = Signal(str)
    fps_changed = Signal(float)

    def __init__(self, source: FrameSource, recognizer: BoardRecognizer, fps: float, region_is_board: bool) -> None:
        super().__init__()
        self.source = source
        self.recognizer = recognizer
        self.fps = max(1.0, fps)
        self.region_is_board = region_is_board
        self._running = True
        self._commands: queue.Queue[Callable[[], None]] = queue.Queue()

    def call(self, fn: Callable[[], None]) -> None:
        """Выполнить функцию в потоке распознавания (потокобезопасно)."""
        self._commands.put(fn)

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        period = 1.0 / self.fps
        last_preview = 0.0
        frames, t_fps = 0, time.monotonic()
        errors = 0
        try:
            while self._running:
                t0 = time.monotonic()
                while not self._commands.empty():
                    try:
                        self._commands.get_nowait()()
                    except Exception:  # noqa: BLE001
                        log.exception("Ошибка команды распознавателя")
                try:
                    frame = self.source.grab()
                    res = self.recognizer.process(frame, self.region_is_board)
                    if not res.plausible and getattr(self.source, "covered", 0.0) > 0.1:
                        res.status = "Окно ChessVision закрывает область захвата — отодвиньте его от доски"
                    errors = 0
                except Exception as exc:  # noqa: BLE001 — захват может временно падать
                    errors += 1
                    log.exception("Ошибка захвата/распознавания")
                    if errors in (1, 10):
                        self.failed.emit(f"Ошибка захвата: {exc}")
                    time.sleep(0.5)
                    continue
                if not res.unchanged or res.stable:
                    self.recognized.emit(res)
                if not res.unchanged:
                    now = time.monotonic()
                    if now - last_preview > 0.25:
                        last_preview = now
                        self.preview.emit(res.board_image if res.board_image is not None else frame)
                frames += 1
                if time.monotonic() - t_fps >= 2.0:
                    self.fps_changed.emit(frames / (time.monotonic() - t_fps))
                    frames, t_fps = 0, time.monotonic()
                dt = time.monotonic() - t0
                if dt < period:
                    time.sleep(period - dt)
        finally:
            try:
                self.source.close()
            except Exception:  # noqa: BLE001
                pass


class EngineBridge(QObject):
    """Переносит колбэки EngineService (фоновый поток) в сигналы Qt."""

    result = Signal(object)  # PositionAnalysis
    error = Signal(str)

    def __init__(self, path: str, settings: EngineSettings) -> None:
        super().__init__()
        self.service = EngineService(path, settings, self._on_result, self._on_error)

    def _on_result(self, a: PositionAnalysis) -> None:
        self.result.emit(a)

    def _on_error(self, msg: str) -> None:
        self.error.emit(msg)

    def start(self) -> None:
        self.service.start()

    def stop(self) -> None:
        self.service.stop()

    def analyze(self, board: chess.Board) -> None:
        self.service.analyze(board)

    def cancel(self) -> None:
        self.service.cancel()

    def configure(self, settings: EngineSettings) -> None:
        self.service.configure(settings)


class ReviewWorker(QThread):
    progress = Signal(int, int)
    finished_ok = Signal(object, str, str)  # GameReview, markdown, note
    failed = Signal(str)

    def __init__(
        self,
        engine_settings: EngineSettings,
        engine_path: str,
        llm_settings: LLMSettings,
        start_fen: str,
        moves: list[chess.Move],
        user_color: chess.Color,
        headers: dict[str, str],
        result: str,
    ) -> None:
        super().__init__()
        es = engine_settings
        self.reviewer = GameReviewer(
            engine_path, es.review_time, es.review_depth, threads=max(1, es.threads), hash_mb=min(es.hash_mb, 256)
        )
        self.llm_settings = llm_settings
        self.start_fen = start_fen
        self.moves = moves
        self.user_color = user_color
        self.headers = headers
        self.result = result

    def cancel(self) -> None:
        self.reviewer.cancel()

    def run(self) -> None:
        try:
            review = self.reviewer.review(
                self.start_fen, self.moves, progress=lambda i, n: self.progress.emit(i, n), result=self.result
            )
            try:
                provider = make_provider(self.llm_settings)
            except LLMError as exc:
                provider = None
                log.warning("LLM: %s", exc)
            res = Coach(provider).explain(review, self.user_color, self.headers)
            self.finished_ok.emit(review, res.markdown, res.note)
        except ReviewCancelled:
            self.failed.emit("Разбор отменён")
        except Exception as exc:  # noqa: BLE001
            log.exception("Ошибка разбора партии")
            self.failed.emit(f"Ошибка разбора: {exc}")


class PuzzleWorker(QThread):
    """Собирает задачи из разобранных партий. Прерванная партия остаётся в очереди на потом."""

    progress = Signal(str)
    added = Signal(int)  # новых задач из очередной партии
    failed = Signal(str)

    def __init__(self, settings: EngineSettings, engine_path: str, db: Database, store: TrainingStore, game_ids: list[int]) -> None:
        super().__init__()
        self.builder = PuzzleBuilder(engine_path, threads=max(1, settings.threads // 2), hash_mb=min(settings.hash_mb, 128))
        self.db, self.store, self.game_ids = db, store, game_ids

    def cancel(self) -> None:
        self.builder.cancelled.set()

    def run(self) -> None:
        try:
            for i, gid in enumerate(self.game_ids, 1):
                row = self.db.get_game(gid)
                if row is None or not row.reviewed:
                    continue
                self.progress.emit(f"Собираю задачи: партия {i} из {len(self.game_ids)}…")
                review = GameReview.from_dict(row.review() or {})
                puzzles = self.builder.build(review, row.user_color == "white", gid, default_book())
                if puzzles is None:
                    return
                self.added.emit(self.store.add_puzzles(gid, puzzles))
        except Exception as exc:  # noqa: BLE001
            log.exception("Ошибка сборки задач")
            self.failed.emit(f"Не удалось собрать задачи: {exc}")


class JudgeWorker(QThread):
    """Оценка одного хода не из базы дебютов: сколько шансов он теряет."""

    judged = Signal(str, str, float, str)  # fen, uci, потеря шансов, лучший ход

    def __init__(self, engine_path: str, board: chess.Board, move: chess.Move) -> None:
        super().__init__()
        self.engine_path, self.board, self.move = engine_path, board.copy(), move

    def run(self) -> None:
        limit = chess.engine.Limit(time=0.5, depth=18)
        try:
            engine = open_engine(self.engine_path)
            try:
                before = analyse_sync(engine, self.board, limit)
                after_board = self.board.copy()
                after_board.push(self.move)
                after = analyse_sync(engine, after_board, limit)
            finally:
                engine.quit()
        except Exception:  # noqa: BLE001 — оценка лишь дополняет ответ тренажёра
            log.exception("Ошибка оценки хода")
            return
        color = self.board.turn
        a, b = before.white_win_percent(), after.white_win_percent()
        loss = max(0.0, a - b if color == chess.WHITE else b - a)
        best = self.board.san(before.best.pv[0]) if before.best and before.best.pv else ""
        self.judged.emit(self.board.fen(), self.move.uci(), loss, best)
