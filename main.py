import argparse
import csv
from datetime import datetime
from pathlib import Path

from process import prepare_data
from profiling import run_benchmark


def _safe_token(value: object) -> str:
    text = str(value)
    safe = []
    for ch in text:
        if ch.isalnum() or ch in ("-", "_", "."):
            safe.append(ch)
        else:
            safe.append("_")
    return "".join(safe).strip("_")


def save_metrics_to_csv(args: argparse.Namespace, results: dict) -> Path:
    metrics_dir = Path("./metrics2")
    metrics_dir.mkdir(parents=True, exist_ok=True)

    file_name = f"{_safe_token(args.model)}__{_safe_token(args.dataset)}.csv"
    output_path = metrics_dir / file_name

    fieldnames = [
        "timestamp",
        "model",
        "dataset",
        "image_size",
        "batch_size",
        "max_length",
        "max_metric_batches",
        "enable_profiling",
        "optimization",
        "latency_ms",
        "quality_metric_name",
        "quality_metric_value",
        "flops",
        "energy_joules",
        "trace_path",
    ]

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "dataset": args.dataset,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "max_metric_batches": args.max_metric_batches,
        "enable_profiling": args.enable_profiling,
        "optimization": args.optimization,
        "latency_ms": results["latency_ms"],
        "quality_metric_name": results["quality_metric_name"],
        "quality_metric_value": results["quality_metric_value"],
        "flops": results["flops"],
        "energy_joules": results["energy_joules"],
        "trace_path": str(results["trace_path"]) if results["trace_path"] is not None else "",
    }

    file_exists = output_path.exists()
    with output_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    return output_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Стенд для тестирования VLM моделей на подготовленных датасетах."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Название модели на Hugging Face (например, llava-hf/llava-1.5-7b-hf).",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["COCO-Caption", "ScienceQA", "TextVQA"],
        help="Датасет для тестирования.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=336,
        help="Размер изображения (будет использован как height=width).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Размер батча.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=100,
        help="Максимальная длина входного текстового запроса в токенах.",
    )
    parser.add_argument(
        "--max-metric-batches",
        type=int,
        default=None,
        help="Ограничить число батчей для расчёта метрик (для ускорения).",
    )
    parser.add_argument(
        "--enable-profiling",
        action="store_true",
        help="Включить профилировку и сохранение trace-файла.",
    )
    parser.add_argument(
        "--prepare-data",
        action="store_true",
        help="Сначала скачать/подготовить датасеты перед запуском.",
    )
    parser.add_argument(
        "--optimization",
        choices=["none", "fp16", "torch_compile", "flash_attention_2"],
        default="none",
        help="Оптимизация модели: none | fp16 | torch_compile | flash_attention_2.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.prepare_data:
        prepare_data()

    print(
        f"\nСтарт теста: model={args.model}, dataset={args.dataset}, "
        f"image_size={args.image_size}, batch_size={args.batch_size}, "
        f"max_length={args.max_length}, profiling={args.enable_profiling}, "
        f"optimization={args.optimization}"
    )

    results = run_benchmark(
        model_name=args.model,
        dataset_name=args.dataset,
        image_size=args.image_size,
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_metric_batches=args.max_metric_batches,
        enable_profiling=args.enable_profiling,
        optimization=args.optimization,
    )

    print("\nТест завершен.")
    print(f"Latency на 1 сэмпл (ms): {results['latency_ms']:.4f}")
    print(f"{results['quality_metric_name']}: {results['quality_metric_value']:.6f}")
    if results["flops"] is None:
        print("FLOPs на 1 сэмпл: недоступно (профилировка отключена)")
    else:
        print(f"FLOPs на 1 сэмпл: {results['flops']:.4f}")
    print(f"Energy на 1 сэмпл (J): {results['energy_joules']:.6f}")
    if results["trace_path"] is not None:
        print(f"Trace path: {results['trace_path']}")
    else:
        print("Trace path: профилировка отключена")
        
    metrics_path = save_metrics_to_csv(args, results)
    print(f"Metrics path: {metrics_path}")


if __name__ == "__main__":
    main()