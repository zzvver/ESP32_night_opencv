# Сравнительный анализ классических методов улучшения дневных снимков на базе OpenCV для фотоловушки на ESP32

Ветка **`daytime-shooting`** содержит реализацию, бенчмарк и аналитический отчёт по методам пакетной постобработки дневных лесных изображений (без нейросетей), полученных с автономной фотоловушки на базе **ESP32** и недорогого модуля камеры **OV2640**.

Контроллер выполняет только съёмку и запись JPEG-кадров на microSD-карту; ресурсоёмкая обработка (выравнивание освещённости, удаление дымки, баланс белого, локальное усиление контраста) перенесена на ПК с использованием Python и OpenCV.

## Структура ветки

```text
├── sd_card_photos/
│   └── sample_day_forest.jpg          # Модельный тестовый кадр (640×480, JPEG 70)
├── src/
│   ├── day_methods.py                 # Реализация 4 однокадровых методов + Exposure Fusion
│   ├── day_metrics.py                 # Метрики: яркость, RMS, контраст Вебера, энтропия
│   └── day_benchmark.py               # Пакетный запуск, CSV-отчёт и визуальный коллаж
├── results/
│   ├── comparisons/
│   │   └── compare_sample_day_forest.jpg
│   ├── exposure_fusion_demo/
│   │   └── fused_demo.jpg
│   ├── msr_hsv/sample_day_forest.jpg
│   ├── dark_channel_dehaze/sample_day_forest.jpg
│   ├── shades_of_gray/sample_day_forest.jpg
│   ├── clahe_lab/sample_day_forest.jpg
│   ├── day_benchmark_metrics.csv
│   └── day_metrics_chart.png
├── README.md
├── REPORT.md
├── requirements.txt
└── .gitignore
```

---

## 1. Обзор методов обработки дневных лесных снимков

### 1.1. Коррекция неравномерной освещённости на основе Retinex (MSR в канале V)

Днём в лесу кадр часто одновременно содержит пересвеченные просветы неба и глубокие тени под кронами. Классический **Multi-Scale Retinex (MSR)** и его модификации с цветовосстановлением **MSRCR** ([Jobson et al., 1997](https://ieeexplore.ieee.org/document/597272)) хорошо выравнивают перепады яркости, но исходная модель «серого мира» в RGB искажает цвет в лесных сценах с преобладанием зелёного.

Поэтому для дневных фотоловушек применяют **MSR только к каналу яркости `V` пространства HSV** ([Зотин, Проскурин, 2023](https://isprs-archives.copernicus.org/articles/XLVIII-2-W3-2023/275/2023/)): используют логарифмическую таблицу соответствий (LUT), гауссово размытие с радиусами `5`, `10`, `15 %` от $\sqrt{S}$ (где $S$ — площадь кадра) и статистическую нормализацию (`StdPrMinMax`) или последующий `CLAHE`.

В более ранней работе [Зотина и Проскурина (2019)](https://isprs-archives.copernicus.org/articles/XLII-2-W12/249/2019/) модифицированный MSR с вейвлет-коррекцией высокочастотных компонент проверялся на **2071 снимке** с 5 фотоловушек природного парка «Ергаки» (примерно по 200 дневных и 200 ночных кадров с камеры). По результатам для дневной съёмки:

| Конфигурация | Precision | Recall | F-мера |
| --- | --- | --- | --- |
| `M-EP` (без MSR и без фильтра пустых кадров) | 0,716 | 0,917 | 0,804 |
| `M-P` (фильтр пустых кадров, без MSR) | — | — | 0,837 |
| `M-E` (MSR, без фильтра пустых кадров) | — | — | 0,852 |
| `M all` (MSR + фильтр пустых кадров) | 0,881 | 0,851 | 0,865 |

Добавление MSR повышает точность и итоговую F-меру, но снижает полноту (`recall`) с `0,917` до `0,851` — это важно учитывать при дальнейшей автоматической детекции животных.

### 1.2. Слияние экспозиций — Exposure Fusion

Метод [Mertens, Kautz, Van Reeth (2007)](https://www.jankautz.com/publications/exposure_fusion.pdf) объединяет серию кадров с разной выдержкой напрямую без построения промежуточного HDR-изображения, взвешивая пиксели по контрасту, насыщенности и оптимальной экспонированности. В OpenCV доступны `cv2.createMergeMertens` (параметры `contrast_weight`, `saturation_weight`, `exposure_weight`) и выравнивание смещений камеры `cv2.createAlignMTB` ([документация OpenCV HDR](https://docs.opencv.org/4.x/d2/df0/tutorial_py_hdr.html)).

**Ограничение для фотоловушек:** `AlignMTB` компенсирует сдвиг самой камеры, но **не** движение животного, поэтому на динамичных сценах возникают артефакты двоения («ghosting»). Метод реализован в `src/day_methods.py` как отдельная функция `fuse_exposures_mertens` для статичных серий кадров.

### 1.3. Удаление дымки и тумана — метод тёмного канала (Dark Channel Prior)

Алгоритм [He, Sun, Tang (2011)](https://people.csail.mit.edu/kaiming/publications/pami10dehaze.pdf) оценивает плотность дымки через минимум по цветовым каналам в локальном окне (`cv2.erode`). Для подавления ореолов на границах объектов карту пропускания рекомендуется уточнять направляющим фильтром ([Guided Filter, 2013](https://people.csail.mit.edu/kaiming/publications/pami12guidedfilter.pdf); [Fast Guided Filter, 2015](https://arxiv.org/pdf/1505.00996v1.pdf)), который в OpenCV находится в `cv2.ximgproc.guidedFilter` (пакет `opencv-contrib`). В базовом скрипте без `opencv-contrib` используется двусторонний фильтр (`cv2.bilateralFilter`).

**Ограничение:** метод ненадёжно работает на участках, близких по цвету к атмосферному свету (яркое небо, снег), где возможна перекоррекция и появление ореолов на резких границах с тёмными стволами.

### 1.4. Коррекция баланса белого — Grey-World и Shades of Gray

Подход [Finlayson & Trezzi (2004)](https://library.imaging.org/cic/articles/12/1/art00008) объединяет алгоритмы Grey-World и Max-RGB как частные случаи нормы Минковского; в среднем наилучшие результаты показала норма **$L_6$** (`Shades of Gray`). В `opencv-contrib` (модуль [`xphoto`](https://docs.opencv.org/3.4.0/de/daa/group__xphoto.html)) доступны готовые реализации `GrayworldWB`, `SimpleWB` и `LearningBasedWB`.

**Ограничение для леса:** из-за преобладания зелёной листвы средний цвет сцены смещён, поэтому в `enhance_shades_of_gray` коэффициенты усиления по каналам ограничены диапазоном `[1/1.35, 1.35]`, чтобы кадр не уходил в пурпурный оттенок.

### 1.5. Локальное выравнивание контраста — CLAHE

Адаптивная гистограммная эквализация с ограничением контраста ([документация OpenCV](https://docs.opencv.org/3.4/d5/daf/tutorial_py_histogram_equalization.html), [`cv2.CLAHE`](https://docs.opencv.org/4.12.0/d6/db6/classcv_1_1CLAHE.html)) выполняется над одноканальным изображением — для цветных кадров в канале яркости **`L` пространства LAB**. Базовые параметры из документации: `clipLimit=2.0`, `tileGridSize=(8, 8)`. При завышении `clipLimit` усиливается шум в тенях, JPEG-артефакты и чрезмерная текстурированность листвы.

### 1.6. Штатные параметры экспозиции и баланса белого сенсора OV2640

Перед постобработкой на ПК полезно задать корректные параметры в прошивке [`esp32-camera`](https://github.com/espressif/esp32-camera) / [ESPHome](https://esphome.io/components/esp32_camera/):

- максимальное разрешение сенсора OV2640 — `1600×1200`;
- экспозиция: `aec_mode` (auto / manual), `ae_level` (от `-2` до `2`), `aec_value` (от `0` до `1200`);
- усиление: `agc_mode`, `agc_gain_ceiling`;
- баланс белого: `wb_mode` (`auto`, `sunny`, `cloudy`, `office`, `home`);
- при работе в энергосберегающем режиме `idle_framerate: 0 fps` требуется задержка стабилизации экспозиции **`500 мс` – `2 с`** для первого кадра.

---

## 2. Экспериментальное сравнение на модельном кадре

> **Примечание:** тестовый снимок `sd_card_photos/sample_day_forest.jpg` (`640×480`, JPEG quality `70`) является **синтетической моделью** дневного лесного кадра (пересвеченные просветы неба, глубокие тени от стволов, утренняя дымка, лёгкий зелёный оттенок и силуэт животного в полутени). Для реальных полевых испытаний достаточно заменить файлы в папке `sd_card_photos/` и заново запустить `src/day_benchmark.py`.

### Результаты измерений (`results/day_benchmark_metrics.csv`)

| Метод | Время, мс | Средняя яркость (0–255) | RMS-контраст | Контраст Вебера | Энтропия, бит |
| --- | --- | --- | --- | --- | --- |
| `original` | 0.0 | 125.15 | 55.82 | 2.56 | 7.2303 |
| `msr_hsv` | 122.0 | 123.20 | 58.87 | 12.33 | 7.6085 |
| `dark_channel_dehaze` | 89.3 | 79.09 | 55.30 | 5.97 | 7.0962 |
| `shades_of_gray` | 10.4 | 120.62 | 54.33 | 2.61 | 7.1824 |
| `clahe_lab` | 96.5 | 126.97 | 54.93 | 2.84 | 7.4755 |

Демо-проверка `fuse_exposures_mertens` на двух синтетических экспозициях (`×0.55` и `×1.35`) выполнена успешно: выходной кадр `results/exposure_fusion_demo/fused_demo.jpg` (`640×480`, средняя яркость `111.4`).

### Визуальное сравнение

![Сравнение дневных методов OpenCV](results/comparisons/compare_sample_day_forest.jpg)

### Сравнительные графики метрик и времени обработки

![Графики метрик дневной обработки](results/day_metrics_chart.png)

### Выводы по эксперименту

- **`msr_hsv`** дал максимальный прирост информационной энтропии (`7.2303 -> 7.6085`), RMS-контраста (`55.82 -> 58.87`) и контраста Вебера (`2.56 -> 12.33`). Чётко выделился объект на переднем плане, но в глубоких тенях на стволах заметно усиление шума.
- **`dark_channel_dehaze`** эффективно убрал белёсую дымку и вернул насыщенность леса (контраст Вебера вырос до `5.97`), однако снизил среднюю яркость (`125.15 -> 79.09`) и сформировал светлые ореолы на резких границах стволов с ярким небом — при использовании на реальных снимках с `opencv-contrib` целесообразно заменить `bilateralFilter` на `guidedFilter`.
- **`shades_of_gray`** отработал быстрее всех (`10.4 мс`) и аккуратно нейтрализовал зеленоватый оттенок неба без искажения яркости (`120.62`) и без появления артефактов.
- **`clahe_lab`** мягко повысил энтропию (`7.4755`) и локальный контраст при сохранении естественной цветопередачи и яркости (`126.97`).

---

## 3. Рекомендуемый конвейер для дневной съёмки

По результатам обзора и теста оптимальная последовательность обработки выглядит так:

1. **Сенсор OV2640:** зафиксировать подходящий `wb_mode` и `ae_level`, заложить задержку стабилизации `0.5–2 с` после пробуждения.
2. **Баланс белого (`shades_of_gray`):** убрать зелёный сдвиг леса с ограничением усиления каналов.
3. **Удаление дымки (`dark_channel_dehaze`):** подключать только при наличии тумана/дымки (лучше с `guidedFilter`).
4. **Выравнивание освещённости (`msr_hsv`):** сгладить перепады между ярким небом и тенью под кронами.
5. **Опционально `clahe_lab`:** аккуратно усилить локальный контраст (невысокий `clipLimit`), чтобы не поднимать шум и текстуру листвы.
6. **`Exposure Fusion`:** использовать отдельно только для статичных сцен без движения животных.

---

## 4. Запуск

```bash
pip install -r requirements.txt
python src/day_benchmark.py --input sd_card_photos --output results
```

---

## 5. Источники

- Zotin A., Proskurin A. *Animal detection in camera trap images using modified MSR and background modeling* (ISPRS, 2019): https://isprs-archives.copernicus.org/articles/XLII-2-W12/249/2019/
- Zotin A., Proskurin A. *Fast MSR in HSV color space* (ISPRS, 2023): https://isprs-archives.copernicus.org/articles/XLVIII-2-W3-2023/275/2023/
- Jobson D. J., Rahman Z., Woodell G. A. *A Multiscale Retinex for Bridging the Gap Between Color Images and the Human Observation of Scenes* (IEEE, 1997): https://ieeexplore.ieee.org/document/597272
- Mertens T., Kautz J., Van Reeth F. *Exposure Fusion* (2007): https://www.jankautz.com/publications/exposure_fusion.pdf
- OpenCV HDR & Exposure Fusion tutorial: https://docs.opencv.org/4.x/d2/df0/tutorial_py_hdr.html
- He K., Sun J., Tang X. *Single Image Haze Removal Using Dark Channel Prior* (TPAMI, 2011): https://people.csail.mit.edu/kaiming/publications/pami10dehaze.pdf
- He K., Sun J., Tang X. *Guided Image Filtering* (TPAMI, 2013): https://people.csail.mit.edu/kaiming/publications/pami12guidedfilter.pdf
- He K., Sun J. *Fast Guided Filter* (arXiv, 2015): https://arxiv.org/pdf/1505.00996v1.pdf
- Finlayson G. D., Trezzi E. *Shades of Gray and Colour Constancy* (CIC, 2004): https://library.imaging.org/cic/articles/12/1/art00008
- OpenCV `xphoto` (white balance): https://docs.opencv.org/3.4.0/de/daa/group__xphoto.html
- OpenCV Histogram Equalization & CLAHE: https://docs.opencv.org/3.4/d5/daf/tutorial_py_histogram_equalization.html, https://docs.opencv.org/4.12.0/d6/db6/classcv_1_1CLAHE.html
- Espressif `esp32-camera`: https://github.com/espressif/esp32-camera
- ESPHome ESP32 Camera Component: https://esphome.io/components/esp32_camera/
- Beery S. et al. *Recognition in Terra Incognita* (ECCV, 2018): https://openaccess.thecvf.com/content_ECCV_2018/html/Beery_Recognition_in_Terra_ECCV_2018_paper.html
- Caltech Camera Traps: https://beerys.github.io/CaltechCameraTraps
- LILA BC (Labeled Information Library of Alexandria): https://lila.science/datasets/
