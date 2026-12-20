"""Обучает сеть для незнакомых наборов фигур (chessvision/vision/data/pieces.onnx).

Исходники — только открытая графика: SVG из third_party/pieces (кроме shapes, там вместо фигур
геометрические знаки) и шахматные символы открытых шрифтов. Снимки чужих сайтов в обучении не
участвуют: они годятся лишь для проверки готовой сети.

Доски генерируются на лету. У каждой свой стиль: цвета, контуры, тени, объём, пропорции, изгиб,
размытие, сжатие, неточная сетка; тип фигур может собираться из разных наборов. Поэтому сеть
запоминает, чем конь отличается от слона, а не рисунок конкретного набора.

Нужны пакеты, которых нет в зависимостях приложения:

    pip install torch onnx
    python tools/train_piece_net.py --minutes 45 --fonts DejaVuSans.ttf NotoSansSymbols2-Regular.ttf
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, IterableDataset, get_worker_info  # noqa: E402

from chessvision.vision.classifier import analyse_cells  # noqa: E402
from chessvision.vision.piece_net import INPUT, NET_PATH, net_features  # noqa: E402

S = 128  # размер исходных фигур
CACHE = ROOT / "build" / "piece_sources.npz"
RECOLOR = {"firi"}  # у этих наборов цвета сторон нетипичны: в исходном виде они сбивают сеть


# ====================================================================== исходные фигуры
def prepare_sources(fonts: list[str]) -> None:
    """SVG и глифы → build/piece_sources.npz (N×12×128×128×4, цвет не умножен на альфу)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from build_open_assets import PIECES, render_svg
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QImage, QPainter, QPainterPath, QPen

    app = QGuiApplication([])  # noqa: F841
    names, out = [], []
    codes = [c + p for c in "wb" for p in "PNBRQK"]
    for folder in sorted(p for p in PIECES.iterdir() if p.is_dir() and p.name != "shapes"):
        t = np.stack([render_svg(folder / f"{c}.svg", S) for c in codes])
        t[..., :3] /= np.maximum(t[..., 3:] / 255, 1e-3)
        names.append(folder.name)
        out.append(np.clip(t, 0, 255).astype(np.uint8))
    solid, line = dict(zip("PNBRQK", "♟♞♝♜♛♚")), dict(zip("PNBRQK", "♙♘♗♖♕♔"))
    for font_file in fonts:
        family = QFontDatabase.applicationFontFamilies(QFontDatabase.addApplicationFont(font_file))[0]
        for mode in ("filled", "outline"):
            t = []
            for code in codes:
                img = QImage(S, S, QImage.Format.Format_ARGB32_Premultiplied)
                img.fill(0)
                p = QPainter(img)
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                font = QFont(family)
                font.setPixelSize(110)

                def path(ch: str, font: QFont = font) -> QPainterPath:
                    q = QPainterPath()
                    q.addText(0, 0, font, ch)
                    b = q.boundingRect()
                    q.translate(S / 2 - b.center().x(), S / 2 - b.center().y())
                    return q

                white = code[0] == "w"
                p.setBrush(QColor("#f5f5f5" if white else "#202020"))
                p.setPen(QPen(QColor("#151515"), 3))
                p.drawPath(path(solid[code[1]]))
                if mode == "outline":
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor("#151515" if white else "#e0e0e0"))
                    p.drawPath(path(line[code[1]]))
                p.end()
                img = img.convertToFormat(QImage.Format.Format_ARGB32)
                t.append(np.frombuffer(img.constBits(), np.uint8).reshape(S, S, 4).copy())
            names.append(f"{Path(font_file).stem}_{mode}")
            out.append(np.stack(t))
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, names=np.array(names), img=np.stack(out))
    print(f"исходных наборов: {len(names)} — {', '.join(names)}")


# ====================================================================== случайные доски
Rng = np.random.Generator


def smooth(r: Rng, size: int, knots: int) -> np.ndarray:
    return cv2.resize(r.standard_normal((knots, knots)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)


def color(r: Rng, lo: float, hi: float, tint: float) -> np.ndarray:
    return np.clip(r.uniform(lo, hi) + r.normal(0, tint, 3), 0, 255).astype(np.float32)


def restyle(r: Rng, src: np.ndarray, force_colors: bool) -> np.ndarray:
    """Один случайный стиль на весь набор. Возвращает 12×S×S×4 с цветом, умноженным на альфу."""
    img = src.copy()
    if force_colors or r.random() < 0.8:
        white_fill, white_edge = color(r, 185, 255, 18), color(r, 0, 215, 18)
        black_fill, black_edge = color(r, 15, 120, 22), color(r, 0, 60, 12)
        if r.random() < 0.3:
            black_edge = color(r, 90, 230, 20)
        if r.random() < 0.25:
            black_fill = color(r, 60, 150, 45)
        for i in range(12):
            g, a = img[i, ..., :3].mean(-1) / 255, img[i, ..., 3] > 128
            if not a.any():
                continue
            lo, hi = np.percentile(g[a], [5, 95])
            t = np.clip((g - lo) / max(hi - lo, 0.05), 0, 1) if hi - lo > 0.08 else np.full_like(g, 1.0 if i < 6 else 0.0)
            if i >= 6:  # у чёрных преобладающий тон становится заливкой, остальное — линиями
                t = np.abs(t - np.median(t[a]))
                t = np.clip(t / max(t[a].max(), 0.2), 0, 1)
                img[i, ..., :3] = black_fill * (1 - t[..., None]) + black_edge * t[..., None]
            else:
                img[i, ..., :3] = white_edge * (1 - t[..., None]) + white_fill * t[..., None]
    fx, fy = r.uniform(0.72, 1.12, 2) if r.random() < 0.5 else [r.uniform(0.78, 1.1)] * 2
    dx = dy = 0
    if r.random() < 0.6:
        amp = r.uniform(0, 5)
        dx, dy = smooth(r, S, 5) * amp, smooth(r, S, 5) * amp
    ty, tx = r.uniform(-8, 8), r.uniform(-3, 3)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    mx = ((xx - S / 2 - tx) / fx + S / 2 + dx).astype(np.float32)
    my = ((yy - S / 2 - ty) / fy + S / 2 + dy).astype(np.float32)
    thickness = int(r.integers(-2, 4)) if r.random() < 0.5 else 0
    mirror_knight = r.random() < 0.15
    shaded = r.random() < 0.5
    light = (yy / S - 0.5) * r.uniform(-60, 60) + (xx / S - 0.5) * r.uniform(-60, 60) * (r.random() < 0.5) + smooth(r, S, 4) * r.uniform(0, 25)
    embossed, relief = r.random() < 0.35, r.uniform(0.3, 1.5)
    flat = r.random() < 0.2
    outlined, outline = r.random() < 0.25, (color(r, 0, 120, 15), color(r, 0, 200, 20))
    width = int(r.integers(2, 6))
    out = np.empty_like(img)
    for i in range(12):
        a = img[i, ..., 3:] / 255
        pm = np.concatenate([img[i, ..., :3] * a, a * 255], -1)
        if mirror_knight and i % 6 == 1:
            pm = pm[:, ::-1]
        pm = cv2.remap(pm, mx, my, cv2.INTER_LINEAR)
        alpha = pm[..., 3:] / 255
        col = pm[..., :3] / np.maximum(alpha, 1e-3)
        if thickness:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(thickness) + 1,) * 2)
            if thickness > 0:
                near = cv2.blur(pm[..., :3], (9, 9)) / np.maximum(cv2.blur(alpha[..., 0], (9, 9))[..., None], 1e-2)
                col = np.where(alpha > 0.5, col, near)
                alpha = cv2.dilate(alpha[..., 0], k)[..., None]
            else:
                alpha = cv2.erode(alpha[..., 0], k)[..., None]
        if flat and (alpha[..., 0] > 0.5).any():
            col = np.broadcast_to(np.median(col[alpha[..., 0] > 0.5], 0), col.shape).copy()
        if outlined:
            wide = cv2.dilate(alpha[..., 0], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1,) * 2))
            col = col * alpha + outline[i // 6] * (1 - alpha)
            alpha = wide[..., None]
        if shaded:
            col = col + light[..., None]
        if embossed:
            h = cv2.GaussianBlur(alpha[..., 0] * 255, (0, 0), 5)
            col = col + ((np.roll(h, 3, 1) - np.roll(h, -3, 1)) * relief * 0.35)[..., None]
        out[i] = np.concatenate([np.clip(col, 0, 255) * alpha, alpha * 255], -1)
    return out


def random_board(r: Rng, sources: np.ndarray, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Изображение доски и 64 метки (0 — пусто, 1…12 — P N B R Q K p n b r q k)."""
    cs = int(r.choice([24, 32, 40, 48, 56, 64, 80, 100]))
    side = cs * 8
    light, dark = color(r, 165, 250, 22), color(r, 50, 175, 28)
    if np.abs(light - dark).mean() < 30:
        dark = dark * 0.6
    big = np.kron(np.add.outer(np.arange(8), np.arange(8)) % 2, np.ones((cs, cs)))[..., None]
    img = (light * (1 - big) + dark * big).astype(np.float32)
    q = r.random()
    if q < 0.35:
        img += (smooth(r, side, int(r.integers(8, 60))) * r.uniform(1, 9))[..., None]
    elif q < 0.5:
        img += (np.sin(np.arange(side) / r.uniform(1.5, 9))[None] * r.uniform(1, 7))[..., None]
    mark = color(r, 90, 230, 60)
    for c in r.choice(64, int(r.choice([0, 2, 2, 2, 3])), replace=False):
        y, x = divmod(int(c), 8)
        w = r.uniform(0.3, 0.6)
        cell = img[y * cs : y * cs + cs, x * cs : x * cs + cs]
        cell[:] = cell * (1 - w) + mark * w
    if r.random() < 0.75:
        img = np.clip(img, 0, 255).astype(np.uint8)
        font = int(r.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX]))
        for i in range(8):
            cv2.putText(img, str(8 - i), (2, i * cs + int(cs * 0.2)), font, cs / 130, (dark if i % 2 == 0 else light).tolist(), 1, cv2.LINE_AA)
            cv2.putText(img, "abcdefgh"[i], (i * cs + cs - int(cs * 0.17), side - 3), font, cs / 130, (dark if i % 2 == 1 else light).tolist(), 1, cv2.LINE_AA)
        img = img.astype(np.float32)
    k = int(r.integers(len(sources)))
    mixed = r.random() < 0.5
    src = sources[k]
    if mixed:  # каждый тип фигуры — из своего набора
        ks = r.integers(len(sources), size=6)
        src = np.stack([sources[ks[i % 6]][i] for i in range(12)])
    pieces = restyle(r, src, mixed or names[k] in RECOLOR or names[k].endswith("_outline"))
    if r.random() < 0.25:  # тень
        strength = r.uniform(0.1, 0.4)
        for i in range(12):
            own = pieces[i, ..., 3]
            shadow = cv2.GaussianBlur(np.roll(own, (int(r.integers(1, 6)), int(r.integers(0, 4))), (0, 1)), (0, 0), 3) * strength
            pieces[i, ..., 3] = np.maximum(own, own + shadow * (1 - own / 255))
    if r.random() < 0.1:  # крупные пиксели
        z = int(r.choice([16, 24, 32]))
        pieces = np.stack([cv2.resize(cv2.resize(p, (z, z), interpolation=cv2.INTER_AREA), (S, S), interpolation=cv2.INTER_NEAREST) for p in pieces])
    sprites = [cv2.resize(p, (cs, cs), interpolation=cv2.INTER_AREA) for p in pieces]
    labels = np.zeros(64, np.int64)
    for c in r.choice(64, int(r.integers(8, 34)), replace=False):
        v = int(r.integers(12))
        y, x = divmod(int(c), 8)
        labels[c] = v + 1
        cell = img[y * cs : y * cs + cs, x * cs : x * cs + cs]
        cell[:] = cell * (1 - sprites[v][..., 3:] / 255) + sprites[v][..., :3]
    img = np.clip(img, 0, 255).astype(np.uint8)
    if r.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), r.uniform(0.3, 1.0) * cs / 48)
    if r.random() < 0.5:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(45, 97))])[1], cv2.IMREAD_COLOR)
    if r.random() < 0.6:  # сетка доски найдена не идеально
        j = r.integers(-1, 2, 4) * max(1, cs // 40)
        m = np.float32([[1 + j[2] / side, 0, j[0]], [0, 1 + j[3] / side, j[1]]])
        img = cv2.warpAffine(img, m, (side, side), borderMode=cv2.BORDER_REPLICATE)
    return img, labels


class Boards(IterableDataset):
    def __init__(self, seed: int) -> None:
        self.seed = seed

    def __iter__(self):
        cv2.setNumThreads(1)
        with np.load(CACHE) as d:
            sources, names = d["img"].astype(np.float32), [str(n) for n in d["names"]]
        r = np.random.default_rng([self.seed, get_worker_info().id])
        while True:
            xs, ys = [], []
            for _ in range(8):
                img, y = random_board(r, sources, names)
                x = net_features(img, analyse_cells(img).background)
                keep = np.r_[np.where(y > 0)[0], r.choice(np.where(y == 0)[0], 8, replace=False)]
                xs.append(x[keep])
                ys.append(y[keep])
            yield torch.from_numpy(np.concatenate(xs).astype(np.float16)), torch.from_numpy(np.concatenate(ys))


def merge(batch):  # noqa: ANN001, ANN201
    return torch.cat([a for a, _ in batch]), torch.cat([b for _, b in batch])


# ====================================================================== сеть
class Net(nn.Module):
    def __init__(self, w: tuple[int, ...] = (32, 64, 96, 128)) -> None:
        super().__init__()

        def block(i: int, o: int, stride: int = 1) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.f = nn.Sequential(
            block(6, w[0], 2), block(w[0], w[0]), block(w[0], w[1], 2), block(w[1], w[1]),
            block(w[1], w[2], 2), block(w[2], w[2]), block(w[2], w[3], 2),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(w[3] * (INPUT // 16) ** 2, 13),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x)


def export(state: dict, path: Path) -> None:
    net = Net()
    net.load_state_dict(state)
    net.eval()
    torch.onnx.export(
        net, torch.zeros(64, 6, INPUT, INPUT), str(path), input_names=["cells"], output_names=["logits"],
        dynamic_axes={"cells": {0: "n"}, "logits": {0: "n"}}, opset_version=13, dynamo=False,
    )  # fmt: skip
    print(f"{path}: {path.stat().st_size // 1024} КБ")


def train(minutes: float, workers: int, seed: int, resume: Path | None) -> dict:
    torch.manual_seed(seed)
    net = Net().to(memory_format=torch.channels_last)
    if resume:
        net.load_state_dict(torch.load(resume))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    t0 = last = time.time()
    losses: list[float] = []
    for x, y in DataLoader(Boards(seed), batch_size=3, num_workers=workers, collate_fn=merge, prefetch_factor=4):
        done = (time.time() - t0) / (minutes * 60)
        if done >= 1:
            break
        for group in opt.param_groups:
            group["lr"] = 2e-3 * min(1, done * 30) * 0.5 * (1 + np.cos(np.pi * done)) + 1e-6
        loss = F.cross_entropy(net(x.float().to(memory_format=torch.channels_last)), y, label_smoothing=0.05)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        for k, v in net.state_dict().items():
            ema[k] = ema[k].lerp(v, 0.005) if v.is_floating_point() else v.clone()
        if time.time() - last > 120:
            last = time.time()
            print(f"{done:4.0%}  шагов {len(losses)}  ошибка {np.mean(losses[-200:]):.3f}", flush=True)
    return ema


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fonts", nargs="*", default=[], help="TTF с шахматными символами (DejaVu Sans, Noto Sans Symbols 2)")
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--resume", type=Path, help="продолжить с весов .pt")
    ap.add_argument("--out", type=Path, default=NET_PATH)
    args = ap.parse_args()
    prepare_sources(args.fonts)
    state = train(args.minutes, args.workers, args.seed, args.resume)
    weights = ROOT / "build" / "piece_net.pt"
    torch.save(state, weights)
    export(state, args.out)
    sys.stdout.flush()
    os._exit(0)  # не ждём рабочие процессы загрузчика


if __name__ == "__main__":
    main()
