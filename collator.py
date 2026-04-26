from typing import Dict, Any, Sequence, Tuple, Optional
from datasets import load_from_disk
from PIL import Image
from transformers import AutoProcessor

import numpy as np
import torch


class BenchmarkCollator:

    def __init__(
            self,
            processor: AutoProcessor,
            processor_config: Dict[str, Any],
            max_length: int = 10,
            image_size: int = 336,
            device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    ):
        self.processor = processor
        if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
            self.processor.tokenizer.padding_side = "left"
        self.processor_config = processor_config

        self.tokenizer = self.processor.tokenizer
        self.max_length = max_length
        self.image_size = image_size
        self.device = device

    def _resize_image(self, image: Optional[Image.Image]) -> Image.Image:
        if image is None or not isinstance(image, Image.Image):
            return Image.new("RGB", (self.image_size, self.image_size), color=(0, 0, 0))
        if image.mode != "RGB":
            image = image.convert("RGB")
        if image.size == (self.image_size, self.image_size):
            return image
        return image.resize((self.image_size, self.image_size), Image.BICUBIC)


    def _batch_truncation(
            self,
            batch: Sequence[Dict[str, Any]]
    ) -> Tuple[Sequence[str], Sequence[Image.Image], Sequence[Any]]:

        if len(batch) == 0:
            raise ValueError("Batch should not be empty")

        if ('full_prompt' not in batch[0].keys() or
            'question' not in batch[0].keys() or
            'image' not in batch[0].keys() or
            'answer' not in batch[0].keys()):
            raise ValueError("Keys: ['full_prompt', 'question', 'image', 'answer'] should be in batch keys")

        full_prompts, questions, images, answers = [], [], [], []

        for idx in range(len(batch)):
            full_prompts.append(batch[idx]['full_prompt'])
            questions.append(batch[idx]['question'])
            images.append(batch[idx]['image'])
            answers.append(batch[idx]['answer'])

        tokenized_batch = self.tokenizer(
            list(full_prompts),
            padding=False,
            truncation=False,
            return_length=True,
        )
        full_prompts = np.array(full_prompts)
        questions = np.array(questions)
        lengths = np.array(tokenized_batch["length"])

        change_mask = lengths > self.max_length
        full_prompts[change_mask] = questions[change_mask]

        tokenized_batch = self.tokenizer(
            list(full_prompts),
            padding=False,
            truncation=True,
            max_length=self.max_length,
        )
        truncated_prompts = self.tokenizer.batch_decode(
            tokenized_batch['input_ids'],
            skip_special_tokens=True
        )
        return truncated_prompts, images, answers

    def _build_chat_conversations(
            self,
            prompts: Sequence[str],
            images: Sequence[Image.Image],
    ) -> Sequence[Sequence[Dict[str, Any]]]:
        conversation_list = []
        for prompt, image in zip(prompts, images):
            content = []

            if prompt is not None and prompt != '':
                content.append({"type": "text", "text": prompt})

            if image is not None and isinstance(image, Image.Image):
                content.append({"type": "image", "image": image})

            conversation_list.append([
                {
                    "role": "user",
                    "content": content,
                }
            ])
        return conversation_list

    def _prepare_inputs(
            self,
            prompts: Sequence[str],
            images: Sequence[Image.Image],
    ) -> Dict[str, Any]:
        chat_template_config = {
            "return_tensors": "pt",
            "padding": True,
            "add_generation_prompt": True,
            "tokenize": True,
            "return_dict": True,
        }
        chat_template_config.update(self.processor_config)

        if hasattr(self.processor, "apply_chat_template"):
            try:
                return self.processor.apply_chat_template(
                    conversation=self._build_chat_conversations(prompts, images),
                    **chat_template_config,
                )
            except Exception:
                pass

        return self.processor(
            text=list(prompts),
            images=list(images),
            return_tensors="pt",
            padding=True,
        )


    def __call__(
            self,
            batch: Sequence[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], Sequence[Any]]:

        prompts, images, answers = self._batch_truncation(batch)
        resized_images = [self._resize_image(image) for image in images]
        inputs = self._prepare_inputs(prompts, resized_images)

        return inputs, answers


#EXAMPLE
if __name__ == '__main__':
    batch = load_from_disk(str('./data/ScienceQA/Validation Transformed'))

    model_name = 'llava-hf/llava-1.5-13b-hf'
    processor = AutoProcessor.from_pretrained(model_name)
    processor_config = {
        'add_generation_prompt': True,
        'tokenize': True,
        'return_dict': True,
    }
    max_length = 100

    collate_fn = BenchmarkCollator(
        processor=processor,
        processor_config=processor_config,
        max_length=max_length,
        image_size=128,
    )
    x, y = collate_fn(batch)
