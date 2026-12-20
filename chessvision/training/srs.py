"""Интервальное повторение (упрощённый SM-2).

Верный ответ отодвигает следующий показ всё дальше, ошибка возвращает карточку через
несколько минут. Время передаётся явно, поэтому расписание легко проверить.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from enum import Enum

AGAIN_DELAY = timedelta(minutes=10)
MIN_EASE, START_EASE = 1.3, 2.5
MAX_DAYS = 365.0
MASTERED_DAYS = 21.0  # интервал, с которого карточка считается выученной


class Grade(str, Enum):
    AGAIN = "again"  # ошибка или просмотр решения
    HARD = "hard"  # решено с подсказкой
    GOOD = "good"
    EASY = "easy"  # решено сразу и быстро


@dataclass(frozen=True)
class Card:
    due: datetime
    interval: float = 0.0  # дни
    ease: float = START_EASE
    reps: int = 0  # верных ответов подряд
    lapses: int = 0  # сколько раз забыта после верного ответа

    @property
    def mastered(self) -> bool:
        return self.interval >= MASTERED_DAYS


def review(card: Card, grade: Grade, now: datetime) -> Card:
    """Новое состояние карточки после ответа."""
    if grade is Grade.AGAIN:
        return replace(
            card,
            due=now + AGAIN_DELAY,
            interval=0.0,
            ease=max(MIN_EASE, card.ease - 0.2),
            reps=0,
            lapses=card.lapses + (1 if card.reps else 0),
        )
    if card.reps == 0:
        interval = {Grade.HARD: 1.0, Grade.GOOD: 1.0, Grade.EASY: 4.0}[grade]
    elif card.reps == 1:
        interval = {Grade.HARD: 2.0, Grade.GOOD: 4.0, Grade.EASY: 7.0}[grade]
        interval = max(interval, card.interval + 1)
    else:
        factor = {Grade.HARD: 1.2, Grade.GOOD: card.ease, Grade.EASY: card.ease * 1.3}[grade]
        interval = max(card.interval * factor, card.interval + 1)
    ease = card.ease + {Grade.HARD: -0.15, Grade.GOOD: 0.0, Grade.EASY: 0.15}[grade]
    interval = min(MAX_DAYS, round(interval, 2))
    return replace(card, due=now + timedelta(days=interval), interval=interval, ease=max(MIN_EASE, round(ease, 2)), reps=card.reps + 1)


def auto_grade(correct: bool, hinted: bool, seconds: float, steps: int = 1) -> Grade:
    """Оценка ответа без вопросов игроку: по ошибкам, подсказкам и времени."""
    if not correct:
        return Grade.AGAIN
    if hinted:
        return Grade.HARD
    return Grade.EASY if seconds <= 8 * max(1, steps) else Grade.GOOD
