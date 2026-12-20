# Сторонние ресурсы

Код ChessVision AI распространяется под лицензией MIT (файл `LICENSE`). Перечисленные ниже
ресурсы принадлежат их авторам и остаются под своими лицензиями; MIT на них не распространяется.
Полные тексты лицензий — в папке `licenses/`.

## Наборы фигур (`pieces/`)

Файлы SVG взяты без изменений из репозитория [lichess-org/lila](https://github.com/lichess-org/lila),
коммит `f821455a3f04bf47ddf20845d6c79c9d10a106bf`, папка `public/piece`. Авторы и лицензии — по файлу `COPYING.md` того же коммита.

| Набор | Автор | Лицензия |
|---|---|---|
| cburnett | Colin M. L. Burnett | GPL-2.0-or-later |
| merida | Armando Hernandez Marroquin | GPL-2.0-or-later |
| mpchess | Maxime Chupin | GPL-3.0-or-later |
| chessnut | Alexis Luengas | Apache-2.0 |
| fantasy, spatial, celtic | Maurizio Monge | MIT |
| rhosgfx | RhosGFX | CC0-1.0 |
| firi | James Faure | CC-BY-4.0 |
| kiwen-suwi | neverRare | CC-BY-4.0 |
| totoy | Kosal Sen | CC-BY-4.0 |
| papercut | Nikolay Anzarov | CC-BY-4.0 |
| shapes | flugsio | CC-BY-SA-4.0 |

Наборы Lichess под лицензиями с запретом коммерческого использования (CC BY-NC-SA: staunty, maestro,
california, tatiana и другие) и с неясной лицензией сюда намеренно не включены.

## База дебютов

`chessvision/training/data/openings.tsv.gz` — названия и ходы 3865 дебютных линий из
[lichess-org/chess-openings](https://github.com/lichess-org/chess-openings), коммит
`48a8c0e733facfdc9a3723fe882e51ec28014074`, лицензия CC0-1.0. Собирается `tools/build_openings.py`.
Русские названия добавлены в этом проекте (`chessvision/training/openings.py`).

## Производные файлы

| Файл | Из чего получен | Как собрать |
|---|---|---|
| `chessvision/vision/data/open_sets.npz` | уменьшенные до 32×32 копии всех наборов из `pieces/`; на каждый набор действует его лицензия из таблицы | `tools/build_open_assets.py` |
| `chessvision/vision/data/digits.npz` | усреднённый вид цифр 1–8 в шрифтах Open Sans, Noto Sans, Roboto (OFL-1.1) и DejaVu Sans | `tools/build_open_assets.py --digits …` |
| `chessvision/vision/data/pieces.onnx` | веса сети, обученной на искажённых изображениях наборов из `pieces/` (кроме shapes) и фигур шрифтов DejaVu Sans и Noto Sans Symbols 2 | `tools/train_piece_net.py` |

## Программы и библиотеки

| Компонент | Лицензия | Примечание |
|---|---|---|
| python-chess | GPL-3.0-or-later | импортируется приложением |
| PySide6 / Qt | LGPL-3.0 | динамически подключаемые библиотеки, см. `licenses/Qt.txt` |
| OpenCV | Apache-2.0 | библиотека FFmpeg из её состава в сборку не входит |
| NumPy | BSD-3-Clause | вместе с OpenBLAS (BSD-3-Clause) и libgfortran (GPL-3.0 с исключением) |
| MSS | MIT | |
| Stockfish | GPL-3.0 | отдельная программа, без изменений |
| Python 3.12 | PSF-2.0 | в готовой сборке; с ним OpenSSL, SQLite, libffi и среда выполнения Microsoft C++ |
| anthropic и его зависимости | Apache-2.0, MIT, BSD, PSF-2.0 | в готовой сборке; список и тексты — в `licenses/python` |
| PyInstaller | GPL-2.0-or-later с исключением для собранных программ | загрузчик готовой сборки |

Исходный код проекта можно использовать по MIT, но **готовая сборка** (установщик) включает python-chess,
поэтому как целое она распространяется на условиях GPL-3.0-or-later. Исходный код сборки — этот репозиторий.
