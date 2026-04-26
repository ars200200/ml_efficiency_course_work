from torch.utils.data import Dataset
from pathlib import Path
from datasets import load_from_disk


class BenchmarkDataset(Dataset):

    def __init__(self, data_path: Path):
        self.data = load_from_disk(data_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]
