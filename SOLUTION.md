# Solution Report

## Objective

This solution implements a benchmarking pipeline for vision-language models on three tasks:

- `COCO-Caption`: image caption generation.
- `ScienceQA`: multiple-choice science question answering with images.
- `TextVQA`: answering questions about text visible in images.

The pipeline runs inference, computes quality metrics, measures latency, estimates GPU energy consumption, and can optionally save PyTorch profiler trace files.

## Implemented Pipeline

The main entry point is `main.py`. It accepts the model, dataset, and runtime parameters, optionally prepares the datasets with `--prepare-data`, runs the benchmark, and stores the results in CSV format.

Data preparation is implemented in `process.py`. For each dataset, samples are downloaded through Hugging Face Datasets and converted into a unified format used by the common dataset wrapper.

Inference and profiling are implemented in `profiling.py`. For each configuration:

- the model and processor are loaded from Hugging Face Transformers;
- a `DataLoader` is created with a custom collator;
- answers are generated with `model.generate`;
- latency per sample is measured;
- energy per sample is estimated through NVML when an NVIDIA GPU is available;
- Chrome trace files are saved to `traces/` when profiling is enabled;
- results are returned to `main.py` and appended to a CSV file.

## Supported Models

The benchmark supports the following models:

- `llava-hf/llava-1.5-7b-hf`
- `llava-hf/llava-1.5-13b-hf`
- `llava-hf/llava-v1.6-mistral-7b-hf`
- `HuggingFaceM4/idefics2-8b`
- `Salesforce/blip2-opt-2.7b`

## Metrics

Different quality metrics are used for different datasets:

- `COCO-Caption`: `rouge_l`
- `ScienceQA`: `f1_macro`
- `TextVQA`: `vqa_accuracy`

The following additional values are saved for each run:

- `latency_ms`: average latency per sample;
- `energy_joules`: estimated energy consumption per sample;
- `flops`: FLOPs per sample when profiling is enabled;
- `trace_path`: path to the PyTorch profiler trace file.

## Optimizations

The CLI supports several execution modes:

- `none`: baseline execution without additional optimizations;
- `fp16`: model loading in `float16` on CUDA;
- `torch_compile`: use of `torch.compile` when available;
- `flash_attention_2`: use of FlashAttention 2 when supported by the model and environment.

For large-scale experiments, the repository includes `run_all_models_8gpu.sh`, which distributes runs across 8 GPUs and sweeps models, datasets, batch sizes, image sizes, maximum sequence lengths, and optimization modes.

## Results

The `metrics/` directory contains 146 saved runs across 5 models and 3 datasets. A brief summary is shown below:

| Dataset | Metric | Best Quality | Fastest Run |
| --- | --- | --- | --- |
| `COCO-Caption` | `rouge_l` | `llava-hf/llava-1.5-7b-hf`, `0.5365`, `138.81 ms`, `fp16` | `Salesforce/blip2-opt-2.7b`, `9.85 ms`, quality `0.1446`, `fp16` |
| `ScienceQA` | `f1_macro` | `llava-hf/llava-1.5-13b-hf`, `0.6902`, `1623.75 ms`, `none` | `Salesforce/blip2-opt-2.7b`, `23.42 ms`, quality `0.1044`, `fp16` |
| `TextVQA` | `vqa_accuracy` | `llava-hf/llava-1.5-7b-hf`, `0.4673`, `642.49 ms`, `none` | `Salesforce/blip2-opt-2.7b`, `30.34 ms`, quality `0.0353`, `fp16` |

The results show that the LLaVA models provide better quality on tasks requiring stronger multimodal reasoning, while BLIP-2 is significantly faster. `Salesforce/blip2-opt-2.7b` achieves the lowest latency, but its quality on `ScienceQA` and `TextVQA` is much lower.

## Reproduction

Install dependencies:

```bash
pip install transformers datasets evaluate scikit-learn pillow numpy tqdm pynvml
```

Set a Hugging Face token if needed:

```bash
export HF_TOKEN="your_huggingface_token"
```

Prepare the data:

```bash
python main.py \
  --prepare-data \
  --model llava-hf/llava-1.5-7b-hf \
  --dataset ScienceQA
```

Run a single experiment:

```bash
python main.py \
  --model llava-hf/llava-1.5-7b-hf \
  --dataset ScienceQA \
  --image-size 336 \
  --batch-size 8 \
  --max-length 200 \
  --optimization fp16
```

Run an experiment with profiling:

```bash
python main.py \
  --model llava-hf/llava-1.5-7b-hf \
  --dataset COCO-Caption \
  --enable-profiling
```

Run the full sweep on 8 GPUs:

```bash
./run_all_models_8gpu.sh --enable-profiling
```

## Conclusion

The solution provides a reproducible benchmarking pipeline for comparing VLM models by quality, speed, energy consumption, and computational cost. The implementation separates data preparation, batch collation, inference, metric computation, and result storage, which makes it straightforward to add new models, datasets, and optimization modes.
