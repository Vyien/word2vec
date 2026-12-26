import numpy as np


class NegativeSampler:
    """Generate samples of negative words based on their frequency."""

    def __init__(
        self, word_counts: dict[int, int], table_size: int, power: float = 0.75
    ):
        self.table_size = table_size
        self.power = power
        self.table = np.zeros(self.table_size, dtype=np.int32)
        self._build_table(word_counts)

    def _build_table(self, word_counts: dict[int, int]):
        """Construct a lookup table for sampling using frequencies."""
        words = np.array(list(word_counts.keys()))
        counts = np.array(list(word_counts.values()))

        weights = counts**self.power
        probs = weights / np.sum(weights)
        cum_probs = np.cumsum(probs)

        start_idx = 0
        for word_idx, cum_prob in zip(words, cum_probs):
            end_index = int(cum_prob * self.table_size)
            if end_index > start_idx:
                self.table[start_idx:end_index] = word_idx
                start_idx = end_index

        if start_idx < self.table_size:
            self.table[start_idx:] = words[-1]

    def sample(self, num_samples: int) -> np.ndarray:
        """Draw an array of negative words from the table."""
        random_indices = np.random.randint(0, self.table_size, size=num_samples)
        return self.table[random_indices]
