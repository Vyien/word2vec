import re
from collections.abc import Iterable
from collections import Counter


class Tokenizer:
    def __init__(self, min_count: int):
        self.pattern = re.compile(r"[a-z0-9]+")
        self.min_count = min_count

        self.word2idx: dict[str, int] = {}
        self.idx2word: dict[int, str] = {}
        self.word_counts: dict[int, int] = {}
        self.vocab_size = 0

    def _clean_and_split(self, text: str) -> list[str]:
        return self.pattern.findall(text.lower())

    def build_vocab(self, text_stream: Iterable):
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
