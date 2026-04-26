# VLM Benchmark

Проект для бенчмаркинга vision-language моделей на датасетах `COCO-Caption`, `ScienceQA` и `TextVQA`.

Скрипты подготавливают датасеты, запускают inference через Hugging Face Transformers, считают качество ответов, latency, энергопотребление и, при включенной профилировке, FLOPs с сохранением trace-файлов.

## Возможности

- Поддержка моделей:
  - `llava-hf/llava-1.5-7b-hf`
  - `llava-hf/llava-1.5-13b-hf`
  - `llava-hf/llava-v1.6-mistral-7b-hf`
  - `HuggingFaceM4/idefics2-8b`
  - `Salesforce/blip2-opt-2.7b`
- Поддержка датасетов:
  - `COCO-Caption`
  - `ScienceQA`
  - `TextVQA`
- Подсчет метрик качества:
  - `COCO-Caption`: `rouge_l`
  - `ScienceQA`: `f1_macro`
  - `TextVQA`: `vqa_accuracy`
- Измерение latency на один сэмпл.
- Оценка energy на один сэмпл через NVML, если доступна NVIDIA GPU.
- Опциональная PyTorch-профилировка с сохранением Chrome trace.
- Массовый запуск экспериментов на 8 GPU.

## Структура проекта

```text
.
├── main.py                  # CLI для запуска одного эксперимента
├── process.py               # скачивание и стандартизация датасетов
├── profiling.py             # benchmark, latency, energy, FLOPs, trace
├── quality_metrics.py       # метрики качества для разных датасетов
├── collator.py              # подготовка batch inputs для VLM processor
├── dataset.py               # Dataset wrapper для Hugging Face datasets
├── inference.py             # пример ручного inference
├── run_all_models_8gpu.sh   # полный sweep по моделям/датасетам/параметрам
├── metrics/                 # ранее сохраненные CSV-метрики
├── metrics2/                # CSV-метрики новых запусков
└── traces/                  # trace-файлы PyTorch profiler
```

## Установка

Рекомендуется использовать отдельное Python-окружение.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

Установите PyTorch под вашу CUDA-версию по инструкции с сайта PyTorch, затем установите остальные зависимости:

```bash
pip install transformers datasets evaluate scikit-learn pillow numpy tqdm pynvml
```

Если модели или датасеты требуют доступ к Hugging Face, задайте токен:

```bash
export HF_TOKEN="your_huggingface_token"
```

## Подготовка данных

Данные можно подготовить отдельной командой:

```bash
python process.py
```

Или через основной запуск:

```bash
python main.py \
  --prepare-data \
  --model llava-hf/llava-1.5-7b-hf \
  --dataset ScienceQA
```

`process.py` скачивает по 300 примеров для каждого датасета и сохраняет их в `./data/<dataset>/Validation Original`, затем приводит к единому формату в `./data/<dataset>/Validation Transformed`.

## Одиночный запуск

Пример запуска одного эксперимента:

```bash
python main.py \
  --model llava-hf/llava-1.5-7b-hf \
  --dataset ScienceQA \
  --image-size 336 \
  --batch-size 8 \
  --max-length 200 \
  --optimization none
```

Для ускоренной проверки можно ограничить число батчей, по которым считаются метрики:

```bash
python main.py \
  --model llava-hf/llava-1.5-7b-hf \
  --dataset TextVQA \
  --batch-size 4 \
  --max-metric-batches 2
```

## Профилировка

Чтобы включить PyTorch profiler и сохранить trace:

```bash
python main.py \
  --model llava-hf/llava-1.5-7b-hf \
  --dataset COCO-Caption \
  --enable-profiling
```

Trace сохраняется в `./traces/*.json` и может быть открыт в Chrome Trace Viewer.

## Оптимизации

Параметр `--optimization` поддерживает:

- `none`: обычный режим.
- `fp16`: загрузка модели в `float16`, доступно только на CUDA.
- `torch_compile`: применение `torch.compile`, если доступно в текущей версии PyTorch.
- `flash_attention_2`: использование `flash_attention_2`, если модель и окружение это поддерживают.

Пример:

```bash
python main.py \
  --model llava-hf/llava-1.5-7b-hf \
  --dataset ScienceQA \
  --optimization fp16
```

## Массовый запуск на 8 GPU

Для запуска полного набора экспериментов:

```bash
./run_all_models_8gpu.sh
```

Скрипт запускает задачи параллельно на GPU `0 1 2 3 4 5 6 7`, перебирая модели, датасеты, batch size, image size, max length и optimization.

Можно указать другой Python binary:

```bash
./run_all_models_8gpu.sh --python-bin .venv/bin/python
```

Можно включить профилировку для всех запусков:

```bash
./run_all_models_8gpu.sh --enable-profiling
```

Логи массового запуска сохраняются в `./logs/benchmarks`.

## Результаты

После каждого запуска `main.py` дописывает строку в CSV-файл:

```text
metrics2/<model>__<dataset>.csv
```

В CSV сохраняются:

- timestamp
- model
- dataset
- image_size
- batch_size
- max_length
- max_metric_batches
- enable_profiling
- optimization
- latency_ms
- quality_metric_name
- quality_metric_value
- flops
- energy_joules
- trace_path

## Важные замечания

- Для больших моделей нужен GPU с достаточным объемом VRAM.
- LLaVA-модели обычно рассчитаны на фиксированное разрешение изображения `336x336`; в sweep изменение image size для них пропускается.
- Если NVML недоступен, энергопотребление будет записано как `0.0`.
- Если профилировка отключена, `flops` и `trace_path` будут пустыми.
- Датасеты и модели загружаются через Hugging Face, поэтому может потребоваться интернет и `HF_TOKEN`.
