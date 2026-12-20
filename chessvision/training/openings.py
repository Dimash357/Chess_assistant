"""Дебюты: распознавание по позиции и тренировка с меняющимися ответами соперника.

База — lichess-org/chess-openings (CC0): около 3800 именованных линий. Дебют определяется
по позиции, а не по порядку ходов, поэтому перестановки распознаются.
"""

from __future__ import annotations

import gzip
import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path

import chess

from ..engine.types import position_key

DATA = Path(__file__).resolve().parent / "data" / "openings.tsv.gz"

FAMILY_RU = {
    "Alekhine Defense": "Защита Алехина", "Benko Gambit": "Волжский гамбит", "Benoni Defense": "Защита Бенони",
    "Bird Opening": "Дебют Бёрда", "Bishop's Opening": "Дебют слона", "Blackmar-Diemer Gambit": "Гамбит Блэкмара — Димера",
    "Blumenfeld Countergambit": "Контргамбит Блюменфельда", "Bogo-Indian Defense": "Защита Боголюбова",
    "Caro-Kann Defense": "Защита Каро-Канн", "Catalan Opening": "Каталонское начало", "Center Game": "Центральный дебют",
    "Colle System": "Система Колле", "Danish Gambit": "Северный гамбит", "Dutch Defense": "Голландская защита",
    "Elephant Gambit": "Центральный контргамбит", "English Defense": "Английская защита", "English Opening": "Английское начало",
    "Englund Gambit": "Гамбит Энглунда", "Four Knights Game": "Дебют четырёх коней", "French Defense": "Французская защита",
    "Grob Opening": "Дебют Гроба", "Grünfeld Defense": "Защита Грюнфельда", "Hungarian Opening": "Венгерское начало",
    "Indian Defense": "Индийская защита", "Italian Game": "Итальянская партия", "King's Gambit": "Королевский гамбит",
    "King's Gambit Accepted": "Принятый королевский гамбит", "King's Gambit Declined": "Отказанный королевский гамбит",
    "King's Indian Attack": "Королевская атака", "King's Indian Defense": "Староиндийская защита",
    "King's Pawn Game": "Открытое начало", "King's Pawn Opening": "Дебют королевской пешки",
    "King's Knight Opening": "Дебют королевского коня", "Latvian Gambit": "Латышский гамбит", "London System": "Лондонская система",
    "Modern Defense": "Современная защита", "Neo-Grünfeld Defense": "Неогрюнфельд", "Nimzo-Indian Defense": "Защита Нимцовича",
    "Nimzo-Larsen Attack": "Дебют Ларсена", "Nimzowitsch Defense": "Дебют Нимцовича (1…Кc6)",
    "Old Indian Defense": "Старая индийская защита", "Owen Defense": "Защита Оуэна", "Petrov's Defense": "Русская партия",
    "Philidor Defense": "Защита Филидора", "Pirc Defense": "Защита Пирца — Уфимцева", "Polish Opening": "Дебют Сокольского",
    "Ponziani Opening": "Дебют Понциани", "Queen's Gambit": "Ферзевый гамбит",
    "Queen's Gambit Accepted": "Принятый ферзевый гамбит", "Queen's Gambit Declined": "Отказанный ферзевый гамбит",
    "Queen's Indian Defense": "Новоиндийская защита", "Queen's Pawn Game": "Дебют ферзевых пешек",
    "Rapport-Jobava System": "Система Раппорта — Джобавы", "Richter-Veresov Attack": "Дебют Вересова", "Ruy Lopez": "Испанская партия",
    "Réti Opening": "Дебют Рети", "Scandinavian Defense": "Скандинавская защита", "Scotch Game": "Шотландская партия",
    "Semi-Slav Defense": "Полуславянская защита", "Sicilian Defense": "Сицилианская защита", "Slav Defense": "Славянская защита",
    "Tarrasch Defense": "Защита Тарраша", "Three Knights Opening": "Дебют трёх коней", "Torre Attack": "Атака Торре",
    "Trompowsky Attack": "Атака Тромповского", "Van Geet Opening": "Дебют Ван Геета", "Vienna Gambit": "Венский гамбит",
    "Vienna Game": "Венская партия", "Zukertort Opening": "Дебют Цукерторта",
}  # fmt: skip
VARIATION_RU = {
    "Accelerated Dragon": "ускоренный дракон", "Advance Variation": "вариант с продвижением пешки", "Alapin Variation": "вариант Алапина",
    "Albin Countergambit": "контргамбит Альбина", "Austrian Attack": "австрийская атака", "Berlin Defense": "берлинская защита",
    "Bishop's Gambit": "гамбит слона", "Budapest Gambit": "будапештский гамбит", "Classical Variation": "классический вариант",
    "Closed": "закрытый вариант", "Dragon Variation": "вариант дракона", "Evans Gambit": "гамбит Эванса",
    "Exchange Variation": "разменный вариант", "Falkbeer Countergambit": "контргамбит Фалькбеера",
    "Fianchetto Variation": "система с фианкетто", "Four Pawns Attack": "атака четырёх пешек",
    "Fried Liver Attack": "атака «жареная печень»", "Giuoco Pianissimo": "тихая игра (пианиссимо)", "Giuoco Piano": "тихая игра",
    "Kan Variation": "вариант Кана", "Kieseritzky Gambit": "гамбит Кизерицкого", "Marshall Attack": "атака Маршалла",
    "Meran Variation": "меранский вариант", "Morphy Defense": "защита Морфи", "Najdorf Variation": "вариант Найдорфа",
    "Open": "открытый вариант", "Orthodox Defense": "ортодоксальная защита", "Panov Attack": "атака Панова",
    "Richter-Rauzer Variation": "атака Рихтера — Раузера", "Sämisch Variation": "вариант Земиша",
    "Scheveningen Variation": "схевенингенский вариант", "Schliemann Defense": "гамбит Яниша", "Scotch Gambit": "шотландский гамбит",
    "Smith-Morra Gambit": "гамбит Морра", "Staunton Gambit": "гамбит Стаунтона", "Symmetrical Variation": "симметричный вариант",
    "Taimanov Variation": "вариант Тайманова", "Tarrasch Variation": "вариант Тарраша", "Two Knights Defense": "защита двух коней",
    "Wing Gambit": "фланговый гамбит", "Winawer Variation": "вариант Винавера", "Steinitz Variation": "вариант Стейница",
    "Chigorin Defense": "защита Чигорина", "Main Line": "главный вариант", "Normal Variation": "основной вариант",
}  # fmt: skip
STATUS_RU = {"Accepted": "принятый", "Declined": "отказанный"}


def name_ru(name: str) -> str:
    """Русское название, где оно устоялось; остальное остаётся как в базе."""
    family, _, rest = name.partition(": ")

    def one(text: str, table: dict[str, str]) -> str:
        if text in table:
            return table[text]
        base, _, status = text.rpartition(" ")
        if status in STATUS_RU and base in table:
            return f"{table[base]} ({STATUS_RU[status]})"
        return text

    if not rest:
        first, _, tail = family.partition(", ")
        return one(first, FAMILY_RU) + (f", {tail}" if tail else "")
    return one(family, FAMILY_RU) + ": " + ", ".join(one(p, VARIATION_RU) for p in rest.split(", "))


def in_group(name: str, group: str) -> bool:
    """Относится ли линия к дебюту: «King's Gambit» включает и принятый, и отказанный."""
    return name.startswith(group) and (len(name) == len(group) or name[len(group)] in ":, ")


@dataclass(frozen=True)
class Opening:
    eco: str
    name: str
    moves: tuple[str, ...]  # UCI от начальной позиции

    @property
    def ru(self) -> str:
        return name_ru(self.name)

    @property
    def family(self) -> str:
        head = re.split(r"[:,]", self.name)[0]
        return re.sub(r" (Accepted|Declined)$", "", head)

    @property
    def gambit(self) -> bool:
        return "gambit" in self.name.lower()


@dataclass
class OpeningInfo:
    """Чем оказалась сыгранная партия."""

    opening: Opening | None = None
    ply: int = 0  # после какого полухода позиция ещё была в базе под этим именем
    gambit: Opening | None = None
    left_book: int | None = None  # первый полуход не по базе (0-based); None — вся партия по базе

    @property
    def title(self) -> str:
        return f"{self.opening.ru} ({self.opening.eco})" if self.opening else ""


class OpeningBook:
    def __init__(self, lines: Iterable[Opening]) -> None:
        self.lines = list(lines)
        self.names: dict[str, Opening] = {}
        self.next: dict[str, dict[str, int]] = {}  # позиция → ход → сколько именованных линий через него идёт
        keys: dict[tuple[str, ...], str] = {}
        boards: dict[tuple[str, ...], chess.Board] = {(): chess.Board()}
        keys[()] = position_key(boards[()])
        self._path: dict[tuple[str, ...], str] = keys
        for line in sorted(self.lines, key=lambda o: len(o.moves)):
            for i, uci in enumerate(line.moves):
                head, full = line.moves[:i], line.moves[: i + 1]
                if full not in keys:
                    b = boards[head].copy(stack=False)
                    b.push_uci(uci)
                    boards[full], keys[full] = b, position_key(b)
                counts = self.next.setdefault(keys[head], {})
                counts[uci] = counts.get(uci, 0) + 1
            self.names.setdefault(keys[line.moves], line)

    @classmethod
    def load(cls, path: Path = DATA) -> "OpeningBook":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            rows = [r.rstrip("\n").split("\t") for r in f]
        return cls(Opening(eco, name, tuple(moves.split())) for eco, name, moves in rows)

    def at(self, board: chess.Board) -> Opening | None:
        return self.names.get(position_key(board))

    def moves_from(self, board: chess.Board) -> dict[str, int]:
        return self.next.get(position_key(board), {})

    def classify(self, moves: Sequence[chess.Move | str], start_fen: str = chess.STARTING_FEN) -> OpeningInfo:
        info = OpeningInfo()
        board = chess.Board(start_fen)
        if board.board_fen() != chess.STARTING_BOARD_FEN:
            return info
        for ply, mv in enumerate(moves):
            uci = mv if isinstance(mv, str) else mv.uci()
            if info.left_book is None and uci not in self.moves_from(board):
                info.left_book = ply
            board.push_uci(uci)
            found = self.at(board)  # и после отхода от базы возможна перестановка обратно
            if found:
                info.opening, info.ply = found, ply + 1
                if found.gambit:
                    info.gambit = found
            if ply >= 40 or (info.left_book is not None and ply - info.left_book > 6):
                break
        return info

    @cached_property
    def groups(self) -> list[tuple[str, int]]:
        """Дебюты и их крупные варианты для выбора: (имя, число линий)."""
        count: dict[str, int] = {}
        for line in self.lines:
            names = {line.family}
            head = line.name.split(", ")[0]
            if ": " in head:
                names.add(head)
            for n in names:
                count[n] = count.get(n, 0) + 1
        return sorted(((n, c) for n, c in count.items() if c >= 2), key=lambda t: (-t[1], t[0]))

    def group_lines(self, group: str) -> list[Opening]:
        return [line for line in self.lines if in_group(line.name, group)]


@lru_cache(maxsize=1)
def default_book() -> OpeningBook:
    return OpeningBook.load()


def move_idea(board: chess.Board, move: chess.Move) -> str:
    """Короткое объяснение дебютного хода — только то, что видно на доске."""
    piece = board.piece_at(move.from_square)
    if piece is None:
        return ""
    ideas: list[str] = []
    if board.is_castling(move):
        return "уводит короля в безопасность и вводит в игру ладью"
    after = board.copy(stack=False)
    after.push(move)
    if after.is_check():
        ideas.append("даёт шах")
    if board.is_capture(move):
        ideas.append("забирает пешку" if board.piece_type_at(move.to_square) in (chess.PAWN, None) else "берёт фигуру")
    center = chess.SquareSet([chess.D4, chess.E4, chess.D5, chess.E5])
    back = 0 if piece.color == chess.WHITE else 7
    if piece.piece_type == chess.PAWN:
        if move.to_square in center:
            ideas.append("занимает центр пешкой")
        elif center & after.attacks(move.to_square):
            ideas.append("бьёт по центру")
    elif piece.piece_type in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(move.from_square) == back:
        ideas.append("развивает " + ("коня" if piece.piece_type == chess.KNIGHT else "слона"))
        if center & after.attacks(move.to_square):
            ideas.append("берёт под контроль центр")
    gained = [s for s in after.attacks(move.to_square) if after.color_at(s) == (not piece.color)]
    worth = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
    names = {chess.KNIGHT: "коня", chess.BISHOP: "слона", chess.ROOK: "ладью", chess.QUEEN: "ферзя"}
    for s in gained:
        kind = after.piece_type_at(s)
        if kind in names and worth[kind] > worth[piece.piece_type]:
            ideas.append(f"нападает на {names[kind]} {chess.square_name(s)}")
            break
    return ", ".join(ideas)


# ====================================================================== тренировка
@dataclass
class MoveStat:
    """Что игрок уже встречал в позиции: память для выбора ответов соперника."""

    seen: int = 0
    wrong: int = 0


@dataclass
class DrillResult:
    kind: str  # group — ход выбранного дебюта; other — известный ход другого дебюта; unknown — нет в базе
    opening: Opening | None = None


@dataclass
class OpeningDrill:
    """Партия по выбранному дебюту. Соперник отвечает разными ходами базы, чаще — теми, что знакомы хуже."""

    book: OpeningBook
    group: str
    color: chess.Color
    stats: dict[tuple[str, str], MoveStat] = field(default_factory=dict)  # (позиция, ход) → статистика
    rng: random.Random = field(default_factory=random.Random)
    board: chess.Board = field(default_factory=chess.Board)
    errors: int = 0
    played: int = 0

    def __post_init__(self) -> None:
        self.tree: dict[str, dict[str, int]] = {}
        lines = self.book.group_lines(self.group)
        if not lines:
            raise ValueError(f"В базе нет дебюта «{self.group}»")
        for line in lines:
            for i, uci in enumerate(line.moves):
                counts = self.tree.setdefault(self.book._path[line.moves[:i]], {})
                counts[uci] = counts.get(uci, 0) + 1

    @property
    def my_turn(self) -> bool:
        return self.board.turn == self.color

    def options(self) -> dict[str, int]:
        return self.tree.get(position_key(self.board), {})

    @property
    def finished(self) -> bool:
        return not self.options()

    @property
    def opening(self) -> Opening | None:
        """Самое точное имя, известное для текущей линии."""
        return self.book.classify([m.uci() for m in self.board.move_stack]).opening

    def check(self, move: chess.Move) -> DrillResult:
        if move.uci() in self.options():
            return DrillResult("group")
        if move.uci() in self.book.moves_from(self.board):
            after = self.board.copy()
            after.push(move)
            return DrillResult("other", self.book.at(after))
        return DrillResult("unknown")

    def play(self, move: chess.Move) -> None:
        """Ход игрока, который остаётся в дебюте."""
        if move.uci() not in self.options():
            raise ValueError("ход вне выбранного дебюта")
        self.played += 1
        self.board.push(move)

    def reply(self) -> chess.Move:
        """Выбирает и делает ответ соперника."""
        options = self.options()
        key = position_key(self.board)

        def weight(uci: str) -> float:
            st = self.stats.get((key, uci), MoveStat())
            return options[uci] ** 0.5 * (1 + 2 * st.wrong) / (1 + st.seen)

        moves = sorted(options)
        uci = self.rng.choices(moves, [weight(m) for m in moves])[0]
        self.stats.setdefault((key, uci), MoveStat()).seen += 1
        move = chess.Move.from_uci(uci)
        self.board.push(move)
        return move

    def blame(self) -> tuple[str, str] | None:
        """Ошибка игрока засчитывается последнему ответу соперника: он будет встречаться чаще."""
        self.errors += 1
        if not self.board.move_stack:
            return None
        prev = self.board.copy()
        uci = prev.pop().uci()
        key = position_key(prev)
        self.stats.setdefault((key, uci), MoveStat()).wrong += 1
        return key, uci
