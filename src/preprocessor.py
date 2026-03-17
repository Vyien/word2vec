import numpy as np
from tokenizer import Tokenizer

from pathlib import Path


class Preprocessor:
    def __init__(self, tokenizer: Tokenizer, chunk_size: int):
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size

        self.current_offset = 0
        self.offsets = [0]

    def preprocess(
        self, input_path: Path, output_path: Path, offsets_path: Path, vocab_path: Path
    ):
        self.tokenizer.build_vocab(self._stream_lines(input_path))
        self.tokenizer.save_vocab(vocab_path)

        with open(output_path, "wb") as output_file:
            lines_buffer = []
            for line in self._stream_lines(input_path):
                lines_buffer.append(line)

                if len(lines_buffer) >= self.chunk_size:
                    self._flush_buffer(lines_buffer, output_file)
                    lines_buffer = []

            if lines_buffer:
                self._flush_buffer(lines_buffer, output_file)

        np.save(offsets_path, np.array(self.offsets, dtype=np.int64))

    def _stream_lines(self, path: Path):
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith(
                    "="
                ):  # TODO: Make some universal regex here, not hardcoded
                    yield line

    def _flush_buffer(self, lines: list[str], file):
        encoded_lines = [self.tokenizer.encode(line) for line in lines]

        for line in encoded_lines:
            length = len(line)
            if length > 0:
                self.current_offset += length
                self.offsets.append(self.current_offset)

        flat_tokens = [word_idx for line in encoded_lines for word_idx in line]
        if flat_tokens:
            np.array(flat_tokens, dtype=np.int32).tofile(file)
