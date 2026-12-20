"""Асинхронная работа со Stockfish.

* ``EngineService`` — фоновый поток для живого анализа: новая позиция отменяет
  устаревший анализ; сначала быстрый предварительный результат, затем углубление;
  LRU-кеш по позиции, повторный анализ неизменившихся позиций не выполняется.
* ``open_engine`` / ``analyse_sync`` — синхронный анализ для разбора партии
  (отдельный процесс движка, чтобы не мешать живому анализу).
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable

import chess
import chess.engine

from ..config import EngineSettings
from .types import EngineLine, PositionAnalysis, position_key

log = logging.getLogger(__name__)

ResultCallback = Callable[[PositionAnalysis], None]
ErrorCallback = Callable[[str], None]


class AnalysisCache:
    """Потокобезопасный LRU-кеш результатов анализа."""

    def __init__(self, capacity: int = 4096) -> None:
        self.capacity = capacity
        self._data: OrderedDict[str, PositionAnalysis] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> PositionAnalysis | None:
        with self._lock:
            item = self._data.get(key)
            if item is not None:
                self._data.move_to_end(key)
            return item

    def put(self, analysis: PositionAnalysis) -> None:
        with self._lock:
            old = self._data.get(analysis.key)
            if old is not None and old.depth > analysis.depth and len(old.lines) >= len(analysis.lines):
                return
            self._data[analysis.key] = analysis
            self._data.move_to_end(analysis.key)
            while len(self._data) > self.capacity:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


def open_engine(path: str, threads: int = 1, hash_mb: int = 64) -> chess.engine.SimpleEngine:
    extra = {}
    if sys.platform == "win32":
        # движок занимает почти все ядра; с обычным приоритетом он тормозил бы распознавание
        extra["creationflags"] = subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
    engine = chess.engine.SimpleEngine.popen_uci(path, timeout=15.0, **extra)
    opts: dict[str, int] = {}
    if "Threads" in engine.options:
        opts["Threads"] = max(1, threads)
    if "Hash" in engine.options:
        opts["Hash"] = max(16, hash_mb)
    if opts:
        engine.configure(opts)
    return engine


def terminal_analysis(board: chess.Board) -> PositionAnalysis | None:
    """Результат для завершённой позиции (анализ движком не нужен)."""
    key = position_key(board)
    if board.is_checkmate():
        return PositionAnalysis(board.fen(), key, final=True, terminal="checkmate")
    if board.is_stalemate() or board.is_insufficient_material():
        return PositionAnalysis(board.fen(), key, final=True, terminal="stalemate" if board.is_stalemate() else "draw")
    return None


def _lines_from_infos(infos: list[chess.engine.InfoDict], board: chess.Board) -> list[EngineLine]:
    lines: list[EngineLine] = []
    for i, info in enumerate(infos, start=1):
        if "score" not in info or not info.get("pv"):
            continue
        lines.append(
            EngineLine(
                multipv=int(info.get("multipv", i)),
                score=info["score"],
                pv=tuple(info["pv"]),
                depth=int(info.get("depth", 0)),
            )
        )
    lines.sort(key=lambda l: l.multipv)
    return lines


def analyse_sync(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    limit: chess.engine.Limit,
    multipv: int = 1,
) -> PositionAnalysis:
    term = terminal_analysis(board)
    if term is not None:
        return term
    n = max(1, min(multipv, board.legal_moves.count()))
    t0 = time.perf_counter()
    infos = engine.analyse(board, limit, multipv=n)
    if isinstance(infos, dict):
        infos = [infos]
    lines = _lines_from_infos(list(infos), board)
    return PositionAnalysis(
        fen=board.fen(),
        key=position_key(board),
        lines=lines,
        depth=min((l.depth for l in lines), default=0),
        nodes=int(infos[0].get("nodes", 0)) if infos else 0,
        nps=int(infos[0].get("nps", 0)) if infos else 0,
        time=time.perf_counter() - t0,
        final=True,
    )


class EngineService:
    """Фоновый живой анализ с отменой устаревших запросов."""

    def __init__(
        self,
        path: str,
        settings: EngineSettings,
        on_result: ResultCallback,
        on_error: ErrorCallback | None = None,
        cache: AnalysisCache | None = None,
    ) -> None:
        self.path = path
        self.settings = settings
        self.on_result = on_result
        self.on_error = on_error or (lambda msg: log.error(msg))
        self.cache = cache or AnalysisCache()
        self._cond = threading.Condition()
        self._request: chess.Board | None = None
        self._generation = 0
        self._running = False
        self._thread: threading.Thread | None = None
        self._engine: chess.engine.SimpleEngine | None = None
        self._reconfigure = False
        self.engine_name = ""

    # ------------------------------------------------------------------ управление
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name="EngineService", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._cond:
            self._running = False
            self._generation += 1
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)
        self._thread = None
        self._quit_engine()

    def configure(self, settings: EngineSettings) -> None:
        with self._cond:
            restart = settings.path != self.settings.path
            self.settings = settings
            if restart:
                self.path = settings.path or self.path
            self._reconfigure = True
            self._generation += 1
            self._cond.notify_all()

    def analyze(self, board: chess.Board) -> None:
        """Неблокирующий запрос анализа; предыдущий запрос отменяется."""
        with self._cond:
            self._request = board.copy(stack=True)
            self._generation += 1
            self._cond.notify_all()

    def cancel(self) -> None:
        with self._cond:
            self._request = None
            self._generation += 1
            self._cond.notify_all()

    @property
    def running(self) -> bool:
        return self._running

    # ------------------------------------------------------------------ поток
    def _ensure_engine(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            s = self.settings
            self._engine = open_engine(self.path, s.threads, s.hash_mb)
            self.engine_name = self._engine.id.get("name", "UCI engine")
            log.info("Движок запущен: %s (Threads=%d, Hash=%d)", self.engine_name, s.threads, s.hash_mb)
        elif self._reconfigure:
            s = self.settings
            try:
                self._engine.configure({"Threads": max(1, s.threads), "Hash": max(16, s.hash_mb)})
            except chess.engine.EngineError as exc:
                log.warning("Не удалось применить настройки движка: %s", exc)
        self._reconfigure = False
        return self._engine

    def _quit_engine(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:  # noqa: BLE001 — процесс мог уже завершиться
                pass
            self._engine = None

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._running and self._request is None:
                    self._cond.wait()
                if not self._running:
                    return
                board = self._request
                self._request = None
                generation = self._generation
            assert board is not None
            try:
                self._analyse_live(board, generation)
            except chess.engine.EngineTerminatedError:
                log.exception("Движок аварийно завершился — перезапуск")
                self._engine = None
                self.on_error("Движок аварийно завершился и будет перезапущен")
            except (OSError, chess.engine.EngineError) as exc:
                log.exception("Ошибка движка")
                self._quit_engine()
                self.on_error(f"Ошибка движка: {exc}")
                time.sleep(1.0)
            except Exception as exc:  # noqa: BLE001 — поток не должен падать
                log.exception("Непредвиденная ошибка анализа")
                self.on_error(f"Ошибка анализа: {exc}")

    def _stale(self, generation: int) -> bool:
        return generation != self._generation or not self._running

    def _analyse_live(self, board: chess.Board, generation: int) -> None:
        term = terminal_analysis(board)
        if term is not None:
            self.on_result(term)
            return
        s = self.settings
        key = position_key(board)
        cached = self.cache.get(key)
        if cached is not None:
            hit = PositionAnalysis(**{**cached.__dict__, "from_cache": True, "fen": board.fen()})
            self.on_result(hit)
            if cached.depth >= s.deep_depth and len(cached.lines) >= min(s.multipv, board.legal_moves.count()):
                return

        engine = self._ensure_engine()
        multipv = max(1, min(s.multipv, board.legal_moves.count()))
        limit = chess.engine.Limit(depth=s.deep_depth, time=s.deep_time)
        t0 = time.perf_counter()
        latest: dict[int, chess.engine.InfoDict] = {}
        last_emit = 0.0
        emitted_preview = False
        result: PositionAnalysis | None = None

        with engine.analysis(board, limit, multipv=multipv) as an:
            for info in an:
                if self._stale(generation):
                    an.stop()
                    break
                if "pv" not in info or "score" not in info:
                    continue
                idx = int(info.get("multipv", 1))
                latest[idx] = info
                if len(latest) < multipv:
                    continue
                depth = min(int(i.get("depth", 0)) for i in latest.values())
                now = time.perf_counter()
                elapsed = now - t0
                # первый результат — как можно раньше (цель < 1 с), далее не чаще 6 раз/с
                preview_ready = depth >= s.preview_depth or elapsed >= s.preview_time
                if not preview_ready:
                    continue
                if emitted_preview and now - last_emit < 0.16:
                    continue
                emitted_preview = True
                last_emit = now
                result = self._make_result(board, key, latest, multipv, elapsed, final=False)
                if cached is None or result.depth > cached.depth:
                    self.on_result(result)

        if self._stale(generation):
            if result is not None:
                self.cache.put(result)
            return
        if latest:
            result = self._make_result(board, key, latest, multipv, time.perf_counter() - t0, final=True)
            self.cache.put(result)
            self.on_result(result)

    @staticmethod
    def _make_result(
        board: chess.Board,
        key: str,
        latest: dict[int, chess.engine.InfoDict],
        multipv: int,
        elapsed: float,
        final: bool,
    ) -> PositionAnalysis:
        infos = [latest[i] for i in sorted(latest)][:multipv]
        lines = _lines_from_infos(infos, board)
        first = infos[0]
        return PositionAnalysis(
            fen=board.fen(),
            key=key,
            lines=lines,
            depth=min(l.depth for l in lines) if lines else 0,
            nodes=int(first.get("nodes", 0)),
            nps=int(first.get("nps", 0)),
            time=elapsed,
            final=final,
        )
