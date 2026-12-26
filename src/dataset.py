import numpy as np
from pathlib import Path
from typing import Generator


class MemmapDataset:
    """Read a binary file and yield center + context pairs."""

    def __init__(
        self,
        bin_path: Path,
        offsets_path: Path,
        word_counts: dict[int, int],
        window_size: int = 2,
        sample_threshold: float = 1e-3,
        subsample: bool = True,
    ) -> None:
        """Initialize the MemmapDataset object."""
        self.corpus = np.memmap(bin_path, dtype=np.int32, mode="r")
        self.offsets = np.load(offsets_path)
        self.window_size = window_size
        self.word_counts = word_counts
        self.subsample = subsample

        total_words = sum(word_counts.values())

        max_word_id = max(word_counts.keys())
        frequencies = np.zeros(max_word_id + 1, dtype=np.float32)
        for word_id, count in word_counts.items():
            frequencies[word_id] = count / total_words

        with np.errstate(divide="ignore", invalid="ignore"):
            keep_probs = (
                np.sqrt(sample_threshold / frequencies) + sample_threshold / frequencies
            )

        keep_probs[frequencies == 0] = 1.0
        self.drop_probs = 1.0 - np.clip(keep_probs, 0.0, 1.0)

    def __iter__(self) -> Generator[tuple[int, int], None, None]:
        """Yield pairs of center and context words ids."""
        num_segments = len(self.offsets) - 1
        segment_order = np.random.permutation(num_segments)

        for p_idx in segment_order:
            start_idx = self.offsets[p_idx]
            end_idx = self.offsets[p_idx + 1]

            segment = self.corpus[start_idx:end_idx]

            if self.subsample:
                rands = np.random.rand(len(segment))
                drop_mask = rands < self.drop_probs[segment]
                surviving_words = segment[~drop_mask]
            else:
                surviving_words = segment

            for i_idx, center_word in enumerate(surviving_words):
                actual_window = np.random.randint(1, self.window_size + 1)

                window_start = max(0, i_idx - actual_window)
                window_end = min(len(surviving_words), i_idx + actual_window + 1)

                for j in range(window_start, window_end):
                    if i_idx == j:
                        continue

                    context_word = surviving_words[j]

                    yield center_word, context_word
