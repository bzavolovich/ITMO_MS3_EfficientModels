# Ускорение GUI-Owl 1.5 2B на Triton

Богдан Заволович · Efficient Models · ИТМО, 2026

[Отчёт](REPORT.md) · [Презентация (PDF)](presentation/slides.pdf) · [Примеры кликов](REPORT.md#примеры-кликов) 

[GUI-Owl 1.5 2B Instruct](https://huggingface.co/mPLUG/GUI-Owl-1.5-2B-Instruct) по скриншоту и инструкции предсказывает точку клика. Цель — ускорить ответ и снизить расход памяти на RTX 3070 Ti с 8 ГБ.

## Результаты на ScreenSpot-V2

| Веса декодера | Попадания | Точность | Decode, токенов/с | До ответа, мс | Пик памяти, ГиБ |
|---|---:|---:|---:|---:|---:|
| BF16 | 985 | 87,79% | 90,7 | 676,0 | 4,25 |
| INT4 в MLP и внимании, G = 128 | 847 | 75,49% | 120,5 | 629,4 | 2,29 |
| **INT4 только в MLP, G = 64** | **972** | **86,63%** | **110,7** | **640,4** | **2,80** |

**При квантовании только MLP** пик памяти снизился на 34,1%, время ответа сократилось на 35,6 мс. Разница в точности с BF16 — −1,16 п. п.

Точность и пик памяти PyTorch измерены на 1 122 заданиях [ScreenSpot-V2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2). Скорость и время — медианы по 1 084 общим заданиям за два прохода. У всех моделей одинаковое разрешение для каждого входа, батч 1 и CUDA Graphs.

## Реализация W4A16

- [Ядро квантования](src/kernels/int4.py) упаковывает два веса INT4 в байт. Масштаб общий для G весов. [QuantLinear](src/quantization/linear.py) принимает активации BF16.
- [GEMM](src/kernels/gemm.py) обрабатывает промпт. [GEMV](src/kernels/gemv.py) вычисляет проекции для одного токена.
- [CUDA Graphs](src/models/decode.py) сокращают паузы между запусками ядер.

## Запуск

Нужны Python 3.12, [uv](https://docs.astral.sh/uv/) и около 2 ГиБ для данных. Начните в корне репозитория.

```bash
cd project
uv sync --locked --python 3.12
source .venv/bin/activate
python -m scripts.prepare_screenspot
python -m pytest -q
```

### Пересчёт без GPU

Linux x86-64 или Mac. Нужны [архив запусков](results/final_runs.tar.gz) и подготовленные данные.

```bash
runs=$(mktemp -d)
tar -xzf results/final_runs.tar.gz -C "$runs"
python -m scripts.summarize_final "$runs" --output "$runs/tables"
```

### Замеры на GPU

Linux x86-64, NVIDIA с поддержкой BF16. Версии для замеров — PyTorch 2.10.0, Transformers 4.57.6, Triton 3.6.0 и CUDA 12.8.

Проверьте свободную память и профиль BF16. Первый запуск скачает веса из Hugging Face.

```bash
nvidia-smi
python -m scripts.check_env --target cuda
python -m scripts.benchmark_bf16 --task web-0052 --budget 1024 --profile
```

Создайте два чекпоинта и запустите сравнение. Два прохода трёх моделей заняли около 74 минут на RTX 3070 Ti.

```bash
mkdir -p results/raw
weights=$(mktemp -d results/raw/weights-XXXXXX)
python -m scripts.validate_w4a16 --offline --scope all --group-size 128 --checkpoint "$weights/all.pt"
python -m scripts.validate_w4a16 --offline --scope mlp --group-size 64 --checkpoint "$weights/mlp.pt"
bash scripts/benchmark_final.sh "$weights/all.pt" "$weights/mlp.pt"
```

Для пересчёта своих замеров запишите в `runs` путь из строки `Complete` и повторите команду `python -m scripts.summarize_final "$runs" --output "$runs/tables"`.

<details>
<summary>Отдельные замеры упаковки, GEMM и GEMV</summary>

```bash
for g in 64 128; do
  python -m scripts.benchmark_int4 --offline --group-size "$g"
  python -m scripts.benchmark_gemm --offline --group-size "$g"
  python -m scripts.benchmark_gemm --offline --group-size "$g" --gemv-config configs/gemv_3070ti.json
done
```

[Параметры GEMV](configs/gemv_3070ti.json) подобраны для RTX 3070 Ti. Замеры сохраняются в `results/raw/`, трассы PyTorch Profiler — в `results/traces/`.

</details>
