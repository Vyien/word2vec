import numpy as np
from pathlib import Path

class MemmapDataset:
    def __init__(self, bin_path: Path, offsets_path: Path, window_size: int = 2):
        self.corpus = np.memmap(bin_path, dtype=np.int32, mode='r')
        self.offsets = np.load(offsets_path)
        self.window_size = window_size

    def __iter__(self):
        for p_idx in range(len(self.offsets) - 1):
            start_idx = self.offsets[p_idx]

            end_idx = self.offsets[p_idx + 1]
            
            for i in range(start_idx, end_idx):
                center_word = self.corpus[i]

                window_start = max(start_idx, i - self.window_size)
                window_end = min(end_idx, i + self.window_size + 1)

                for j in range(window_start, window_end):
                    if i==j:
                        continue

                    context_word = self.corpus[j]

                    yield center_word, context_word