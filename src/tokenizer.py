import re
from collections.abc import Iterable
from collections import Counter
from pathlib import Path
import json

class Tokenizer:
    def __init__(self, min_count: int = 5, pattern: str = r"[a-z0-9]+"):
        self.pattern = re.compile(pattern)
        self.min_count = min_count

        self.word2idx: dict[str, int] = {}
        self.idx2word: dict[int, str] = {}
        self.word_counts: dict[int, int] = {}
        self.vocab_size = 0

    def _clean_and_split(self, text: str) -> list[str]:
        return self.pattern.findall(text.lower())

    def build_vocab(self, text_stream: Iterable):
        self.word2idx.clear()
        self.idx2word.clear()
        self.word_counts.clear()
        self.vocab_size = 0
        
        freq = Counter()
        for text in text_stream:
            freq.update(self._clean_and_split(text))

        idx = 0
        for word, count in freq.items():
            if count >= self.min_count:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                self.word_counts[idx] = count
                idx += 1
        self.vocab_size = len(self.word2idx)

    def encode(self, text: str) -> list[int]:
        words = self._clean_and_split(text)
        return [self.word2idx[word] for word in words if word in self.word2idx]

    def decode(self, indices: list[int]) -> list[str]:
        return [self.idx2word[idx] for idx in indices if idx in self.idx2word]

    def save_vocab(self, path: Path):
        data = {
            "pattern": self.pattern.pattern,
            "min_count": self.min_count,
            "vocab_size": self.vocab_size,
            "word2idx": self.word2idx,
            "idx2word": self.idx2word,
            "word_counts": self.word_counts
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load_vocab(self, path: Path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.pattern = re.compile(data.get("pattern", r"[a-z0-9]+"))
            self.min_count = data["min_count"]
            self.vocab_size = data["vocab_size"]
            self.word2idx = data["word2idx"]
            self.idx2word = {int(k): v for k, v in data["idx2word"].items()}
            self.word_counts = {int(k): v for k, v in data["word_counts"].items()}
