import time
import os
import torch
from torch.profiler import profile, schedule, record_function, ProfilerAction

from transformers import AutoModelForImageTextToText, AutoProcessor
from dataset import BenchmarkDataset
from collator import BenchmarkCollator
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Any, Dict, Literal, Optional
from tqdm import tqdm
from quality_metrics import compute_quality_metric, extract_assistant_answer


access_token = os.getenv("HF_TOKEN", '')


try:
    from pynvml import (
        nvmlInit,
        nvmlDeviceGetHandleByIndex,
        nvmlDeviceGetPowerUsage,
    )
    nvmlInit()
    _nvml_handle = nvmlDeviceGetHandleByIndex(0)
    _nvml_available = True
except Exception:
    _nvml_handle = None
    _nvml_available = False


def get_gpu_power():
    if not _nvml_available or not torch.cuda.is_available():
        return 0.0
    try:
        return nvmlDeviceGetPowerUsage(_nvml_handle) / 1000.0
    except Exception:
        return 0.0


def _safe_token(value: object) -> str:
    text = str(value)
    safe = []
    for ch in text:
        if ch.isalnum() or ch in ("-", "_", "."):
            safe.append(ch)
        else:
            safe.append("_")
    return "".join(safe).strip("_")


def _trace_export(prof: torch.profiler.profile, output_trace_path: Path):
    output_trace_path.parent.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(output_trace_path))


def _move_to_device(value: Any, device: str) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    return value


def _move_inputs_to_device(inputs: Dict[str, Any], device: str) -> Dict[str, Any]:
    return {key: _move_to_device(value, device) for key, value in inputs.items()}


def _default_max_new_tokens(dataset_name: str) -> int:
    if dataset_name == "TextVQA":
        return 10
    if dataset_name == "ScienceQA":
        return 5
    if dataset_name == "COCO-Caption":
        return 30
    return 20


def _generation_kwargs(processor: AutoProcessor, max_new_tokens: int) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "do_sample": False,
        "max_new_tokens": max_new_tokens,
    }
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None:
        if getattr(tokenizer, "pad_token_id", None) is not None:
            kwargs["pad_token_id"] = tokenizer.pad_token_id
        elif getattr(tokenizer, "eos_token_id", None) is not None:
            kwargs["pad_token_id"] = tokenizer.eos_token_id
        if getattr(tokenizer, "eos_token_id", None) is not None:
            kwargs["eos_token_id"] = tokenizer.eos_token_id
    return kwargs


def _extract_generated_tokens(
        generated_ids: torch.Tensor,
        model_inputs: Dict[str, Any],
) -> list:
    input_ids = model_inputs.get("input_ids")
    if (
        isinstance(input_ids, torch.Tensor)
        and isinstance(generated_ids, torch.Tensor)
        and generated_ids.ndim == 2
        and input_ids.ndim == 2
        and generated_ids.shape[1] > input_ids.shape[1]
    ):
        prompt_length = input_ids.shape[1]
        generated_prefix = generated_ids[:, :prompt_length]
        if torch.equal(generated_prefix.detach().cpu(), input_ids.detach().cpu()):
            return [seq[prompt_length:].detach().cpu() for seq in generated_ids]
    return [seq.detach().cpu() for seq in generated_ids]


def _run_metrics(
    model: torch.nn.Module,
    processor: AutoProcessor,
    dataset_name: str,
    dataloader: torch.utils.data.dataloader.DataLoader,
    device: str,
    max_new_tokens: int,
    max_metric_batches: Optional[int] = None,
):
    model.eval()
    total_samples = 0
    total_latency_s = 0.0
    total_energy_j = 0.0
    generated_sequences = []
    references = []

    total_batches = len(dataloader)
    if max_metric_batches is not None and max_metric_batches > 0:
        total_batches = min(total_batches, max_metric_batches)

    with torch.inference_mode():
        for batch_idx, (inputs, answers) in enumerate(
            tqdm(dataloader, total=total_batches, desc='Вычисление метрик')
        ):
            if batch_idx >= total_batches:
                break
            batch_size = len(answers)
            if batch_size == 0:
                continue

            power_before = get_gpu_power()
            start_time = time.perf_counter()

            model_inputs = _move_inputs_to_device(inputs, device)
            generated_ids = model.generate(
                **model_inputs,
                **_generation_kwargs(processor, max_new_tokens),
            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            end_time = time.perf_counter()
            power_after = get_gpu_power()

            latency_s = end_time - start_time
            avg_batch_power_w = (power_before + power_after) / 2.0
            batch_energy_j = avg_batch_power_w * latency_s

            total_samples += batch_size
            total_latency_s += latency_s
            total_energy_j += batch_energy_j

            generated_sequences.extend(_extract_generated_tokens(generated_ids, model_inputs))
            references.extend(answers)

    if total_samples == 0:
        return {
            'latency_ms': 0.0,
            'energy_joules': 0.0,
        }

    latency_ms_per_sample = (total_latency_s / total_samples) * 1000.0
    energy_j_per_sample = total_energy_j / total_samples

    decoded_predictions = processor.batch_decode(generated_sequences, skip_special_tokens=True)
    predictions = [extract_assistant_answer(text) for text in decoded_predictions]
    quality_metrics = compute_quality_metric(dataset_name, predictions, references)

    return {
        'latency_ms': latency_ms_per_sample,
        'energy_joules': energy_j_per_sample,
        **quality_metrics,
    }


def _run_profiling(
    model: torch.nn.Module,
    processor: AutoProcessor,
    model_name: str,
    dataloader: torch.utils.data.dataloader.DataLoader,
    device: str,
    max_new_tokens: int,
    profiler_config: Dict,
    schedule_config: Dict,
    output_trace_path: Path,
):
    model.eval()
    scheduler = schedule(**schedule_config)

    profiled_steps = (
        schedule_config.get('wait', 0)
        + schedule_config.get('warmup', 0)
        + schedule_config.get('active', 0)
    ) * schedule_config.get('repeat', 1)
    total_steps = max(1, profiled_steps)

    total_flops = 0.0
    total_samples = 0
    step_idx = 0

    with profile(
        schedule=scheduler,
        on_trace_ready=lambda p: _trace_export(p, output_trace_path),
        **profiler_config
    ) as prof:
        with torch.inference_mode():
            for inputs, answers in tqdm(dataloader, total=total_steps, desc='Профилировка модели'):
                batch_size = len(answers)
                if batch_size == 0:
                    continue

                profiler_action = scheduler(step_idx)
                if profiler_action in (ProfilerAction.RECORD, ProfilerAction.RECORD_AND_SAVE):
                    total_samples += batch_size

                with record_function(f"{model_name}"):
                    model_inputs = _move_inputs_to_device(inputs, device)
                    model.generate(
                        **model_inputs,
                        **_generation_kwargs(processor, max_new_tokens),
                    )

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                prof.step()
                step_idx += 1
                if prof.step_num >= total_steps:
                    break

        for evt in prof.key_averages():
            evt_flops = getattr(evt, 'flops', 0)
            if evt_flops is not None:
                total_flops += float(evt_flops)

    flops_per_sample = (total_flops / total_samples) if total_samples > 0 else 0.0 
    return {
        'flops': flops_per_sample,
        'trace_path': output_trace_path,
    }


def run_benchmark(
        model_name: str,
        dataset_name: str,
        image_size: int = 336,
        batch_size: int = 8,
        max_length: int = 10000,
        max_metric_batches: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        enable_profiling: bool = True,
        optimization: Literal["none", "fp16", "torch_compile", "flash_attention_2"] = "none",
):
    if max_new_tokens is None:
        max_new_tokens = _default_max_new_tokens(dataset_name)

    dataset_path = Path(f'./data/{dataset_name}/Validation Transformed')
    trace_name = (
        f"model-{_safe_token(model_name)}"
        f"__dataset-{_safe_token(dataset_name)}"
        f"__img-{image_size}"
        f"__bs-{batch_size}"
        f"__maxlen-{max_length}"
        f"__maxnew-{max_new_tokens}"
        f"__opt-{_safe_token(optimization)}"
    )
    output_trace_path = Path(f'./traces/{trace_name}.json')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model_kwargs = {
        'device_map': 'cuda' if torch.cuda.is_available() else None,
        'token': access_token,
    }
    if optimization == "fp16":
        if torch.cuda.is_available():
            model_kwargs['dtype'] = torch.float16
        else:
            raise RuntimeError("Fp16 доступен только на CUDA. Используется обычный режим.")
    elif optimization == "flash_attention_2":
        if torch.cuda.is_available():
            model_kwargs['attn_implementation'] = 'flash_attention_2'
        else:
            raise RuntimeError("Flash attention_2 доступен только на CUDA. Используется обычный режим.")

    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        **model_kwargs,
    )

    if not torch.cuda.is_available():
        model = model.to(device)
    if optimization == "torch_compile":
        if hasattr(torch, "compile"):
            model = torch.compile(model)
        else:
            print("Torch.compile недоступен в этой версии PyTorch. Используется обычный режим.")

    processor = AutoProcessor.from_pretrained(model_name, token=access_token)
    dataset = BenchmarkDataset(dataset_path)

    processor_config = {
        'add_generation_prompt': True,
        'tokenize': True,
        'return_dict': True,
    }

    schedule_config = {
        'wait': 1,
        'warmup': 1,
        'active': 1,
        'repeat': 1
    }

    profiler_config = {
        'activities': (
            [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            if torch.cuda.is_available()
            else [torch.profiler.ProfilerActivity.CPU]
        ),
        'record_shapes': True,
        'profile_memory': True,
        'with_stack': True,
        'with_flops': True
    }

    collate_fn = BenchmarkCollator(
        processor=processor,
        max_length=max_length,
        processor_config=processor_config,
        image_size=image_size,
        device=device
    )

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        collate_fn=collate_fn,
        shuffle=True,
        num_workers=4
    )

    results = _run_metrics(
        model=model,
        processor=processor,
        dataset_name=dataset_name,
        dataloader=dataloader,
        device=device,
        max_new_tokens=max_new_tokens,
        max_metric_batches=max_metric_batches,
    )

    if enable_profiling:
        profiling_results = _run_profiling(
            model=model,
            processor=processor,
            model_name=model_name,
            dataloader=dataloader,
            device=device,
            max_new_tokens=max_new_tokens,
            profiler_config=profiler_config,
            schedule_config=schedule_config,
            output_trace_path=output_trace_path,
        )
        results.update(profiling_results)
    else:
        results.update({
            'flops': None,
            'trace_path': None,
        })

    return results


if __name__ == '__main__':
    dataset_path = 'COCO-Caption'
    model_name = 'llava-hf/llava-1.5-7b-hf'
    run_benchmark(model_name, dataset_path)
