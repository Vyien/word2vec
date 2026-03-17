import re
import numpy as np
from typing import IO
from pathlib import Path
from collections.abc import Iterator


from tokenizer import Tokenizer


class Preprocessor:
    """Reads text, builds vocabulary via the Tokenizer, and writes tokenized binary corpus + segment offsets."""

    def __init__(
        self, tokenizer: Tokenizer, chunk_size: int, skip_pattern: str = r"^="
    ) -> None:
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.skip_pattern: re.Pattern[str] = re.compile(skip_pattern)

        self.current_offset: int = 0
        self.offsets: list[int] = [0]

    def preprocess(
        self, input_path: Path, output_path: Path, offsets_path: Path, vocab_path: Path
    ) -> None:
        """Build vocabulary from input, then encode the corpus."""
        self.tokenizer.build_vocab(self._stream_lines(input_path))
        self.tokenizer.save_vocab(vocab_path)
        self.encode_corpus(input_path, output_path, offsets_path)

    def encode_corpus(
        self, input_path: Path, output_path: Path, offsets_path: Path
    ) -> None:
        """Encode a corpus using vocabulary."""
        self.current_offset = 0
        self.offsets = [0]

        with open(output_path, "wb") as output_file:
            lines_buffer: list[str] = []
            for line in self._stream_lines(input_path):
                lines_buffer.append(line)

                if len(lines_buffer) >= self.chunk_size:
                    self._flush_buffer(lines_buffer, output_file)
                    lines_buffer = []

            if lines_buffer:
                self._flush_buffer(lines_buffer, output_file)

        np.save(offsets_path, np.array(self.offsets, dtype=np.int64))

    def _stream_lines(self, path: Path) -> Iterator[str]:
        """Yield not empty lines that don't match skip_pattern."""
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if line and not self.skip_pattern.match(line):
                    yield line

    def _flush_buffer(self, lines: list[str], file: IO[bytes]) -> None:
        """Encode buffered lines and write them to the binary corpus file + update offsets."""
        encoded_lines = [self.tokenizer.encode(line) for line in lines]

        for line in encoded_lines:
            length = len(line)
            if length > 0:
                self.current_offset += length
                self.offsets.append(self.current_offset)

        flat_tokens = [word_idx for line in encoded_lines for word_idx in line]
        if flat_tokens:
            np.array(flat_tokens, dtype=np.int32).tofile(file)
