import os
from transformers import AutoModelForImageTextToText, AutoProcessor
from dataset import BenchmarkDataset
from collator import BenchmarkCollator
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import torch

access_token = os.getenv("HF_TOKEN", '')

if __name__ == '__main__':
    dataset_path = Path('./data/ScienceQA/Validation Transformed')
    model_name = 'llava-hf/llava-1.5-7b-hf'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        device_map=device,
        token=access_token)

    processor = AutoProcessor.from_pretrained(model_name, token=access_token)
    dataset = BenchmarkDataset(dataset_path)

    #LLAVA не поддерживает разные разрешения изображений (336x336)
    processor_config = {
        'return_tensors': 'pt',
        'padding': True,
        'do_center_crop': True,
        'crop_size': {
            'height': 336,
            'width': 336
        },
        'add_generation_prompt': True,
        'tokenize': True,
        'return_dict': True,
    }
    max_length = 10000 # макс длинна вопроса в токенах

    collate_fn = BenchmarkCollator(processor=processor,
                                   max_length=max_length,
                                   processor_config=processor_config,
                                   device=device)

    dataloader = DataLoader(dataset=dataset,
               batch_size=32,
               collate_fn=collate_fn,
               shuffle=True,
               num_workers=0)

    for inputs, answers in tqdm(dataloader, 'Грузим батчи люто'):
        generate_ids = model.generate(**inputs, max_new_tokens=100)
        batch_output = processor.batch_decode(generate_ids, skip_special_tokens=True)

        for output in batch_output:
            user_part, assistant_part = output.split("ASSISTANT:", 1)

            question = user_part.replace("USER:", "", 1).strip()
            answer = assistant_part.strip()

            print('Question: \n', question, end='\n\n')
            print('Answer: \n', answer, end='\n\n')
            print('-' * 100, end='\n')