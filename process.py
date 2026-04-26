from datasets import load_dataset, Dataset, load_from_disk
from typing import List, Dict
from pathlib import Path
from tqdm import tqdm

import shutil
import random
import os

SEED = 42
random.seed(SEED)
access_token = os.getenv("HF_TOKEN", '')

def is_dataset_saved(dataset_dir: Path) -> bool:
    """
    Проверяет, что датасет сохранён через save_to_disk.
    Обычно HuggingFace Dataset сохраняет data-00000-of-00001.arrow,
    state.json и dataset_info.json.
    """
    required_files = ["state.json", "dataset_info.json"]
    return dataset_dir.exists() and dataset_dir.is_dir() and all(
        (dataset_dir / file_name).exists() for file_name in required_files
    )


def download(dataset_name: str, output_dir: Path, subset_size: int = 300, force: bool = False) -> None:
    output_folder_name = "Validation Original"
    original_path = output_dir / output_folder_name

    if is_dataset_saved(original_path) and not force:
        print(f"[SKIP] {dataset_name}: данные уже скачаны -> {original_path}")
        return

    if output_dir.exists() and force:
        shutil.rmtree(str(output_dir))

    output_dir.mkdir(parents=True, exist_ok=True)
    original_path.mkdir(parents=True, exist_ok=True)

    if dataset_name.lower().find("coco") != -1:
        name = "lmms-lab/COCO-Caption"
        split = "val"

    elif dataset_name.lower().find("scienceqa") != -1:
        name = "derek-thomas/ScienceQA"
        split = "validation"

    elif dataset_name.lower().find("textvqa") != -1:
        name = "vikhyatk/textvqa_val"
        split = "validation"

    else:
        raise ValueError(f"Unknown dataset name {dataset_name}")

    ds = load_dataset(name, split=split, streaming=True)
    subset = list(ds.shuffle(seed=SEED, buffer_size=4 * subset_size).take(subset_size))
    subset = Dataset.from_list(subset)

    if original_path.exists():
        shutil.rmtree(str(original_path))
    subset.save_to_disk(original_path)

    print(f"{dataset_name}: данные скачаны -> {original_path}")


def standardize(dataset_path: Path, output_dir: Path, force: bool = False) -> None:
    output_folder_name = "Validation Transformed"
    transformed_path = output_dir / output_folder_name
    result: List[Dict] = []

    if is_dataset_saved(transformed_path) and not force:
        print(f"{dataset_path.parent.name}: данные уже преобразованы -> {transformed_path}")
        return

    if not is_dataset_saved(dataset_path):
        raise FileNotFoundError(f"Исходный датасет не найден: {dataset_path}")

    dataset = load_from_disk(str(dataset_path))

    if str(dataset_path).lower().find("scienceqa") != -1:
        for row in dataset:
            full_prompt = "Lecture\n" + "-" * 20 + "\n"
            full_prompt += row["lecture"] + "\n\n"
            full_prompt += "Hint\n" + "-" * 20 + "\n"
            full_prompt += row["hint"] + "\n\n"
            full_prompt += "Question\n" + "-" * 20 + "\n"
            full_prompt += row["question"] + "\n\n"

            full_prompt += (
                "Choose the correct answer from the options below. "
                "Return only the number of the selected option.\n\n"
            )

            for idx, choice in enumerate(row["choices"]):
                full_prompt += f"{idx}) {choice}\n"

            result.append({
                "full_prompt": full_prompt,
                "question": row["question"],
                "answer": row["answer"],
                "image": row["image"],
            })

    elif str(dataset_path).lower().find("textvqa") != -1:
        for row in dataset:
            full_prompt = 'Answer the question as briefly and accurately as possible:\n' +  row["question"]
            answer = row["answers"] if "textvqa" in str(dataset_path).lower() else row["answer"]

            result.append({
                "full_prompt": full_prompt,
                "question": full_prompt,
                "answer": answer,
                "image": row["image"],
            })
    elif str(dataset_path).lower().find("coco") != -1:
        for row in dataset:
            full_prompt = 'Answer the question as accurately as possible:\n' +  row["question"]
            answer = row["answers"] if "textvqa" in str(dataset_path).lower() else row["answer"]

            result.append({
                "full_prompt": full_prompt,
                "question": full_prompt,
                "answer": answer,
                "image": row["image"],
            })

    else:
        raise ValueError(f"Unknown dataset path {dataset_path}")

    if transformed_path.exists():
        shutil.rmtree(str(transformed_path))

    dataset = Dataset.from_list(result)
    dataset.save_to_disk(transformed_path)

    print(f"{dataset_path.parent.name}: данные преобразованы -> {transformed_path}")


def prepare_data(force: bool = False):
    dataset_names = ["TextVQA", 'COCO-Caption', 'ScienceQA']
    output_dir = Path("./data")

    for dataset_name in tqdm(dataset_names, desc="Подготовка датасетов"):
        dataset_root = output_dir / dataset_name
        original_path = dataset_root / "Validation Original"

        download(dataset_name, dataset_root, subset_size=300, force=force)
        standardize(original_path, dataset_root, force=force)


if __name__ == "__main__":
    prepare_data()