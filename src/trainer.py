import time
import numpy as np
from pathlib import Path
from tokenizer import Tokenizer
from dataset import MemmapDataset
from negativesampler import NegativeSampler
from dataloader import DataLoader
from model import SkipGramModel


class Trainer:
    def __init__(
        self,
        bin_path: Path,
        offsets_path: Path,
        vocab_path: Path,
        embeddings_path: Path,
        dim: int = 100,
        lr: float = 0.025,
        epochs: int = 3,
        batch_size: int = 512,
        num_negatives: int = 5,
        window_size: int = 2,
        negative_sampler_table_size: int = 10_000_000,
        sample_threshold: float = 1e-3,
        val_bin_path: Path = None,
        val_offsets_path: Path = None,
    ):

        self.dim = dim
        self.initial_lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.num_negatives = num_negatives

        self.bin_path = bin_path
        self.offsets_path = offsets_path
        self.vocab_path = vocab_path

        self.embeddings_path = embeddings_path
        self.window_size = window_size
        self.negative_sampler_table_size = negative_sampler_table_size

        self.sample_threshold = sample_threshold

        self.val_bin_path = val_bin_path
        self.val_offsets_path = val_offsets_path

    def train(self):
        if not self.bin_path.exists():
            raise FileNotFoundError(
                f"Missing file {self.bin_path}. Frist run preprocessor"
            )

        tokenizer = Tokenizer()
        tokenizer.load_vocab(self.vocab_path)

        vocab_size = tokenizer.vocab_size
        word_counts = tokenizer.word_counts

        dataset = MemmapDataset(
            self.bin_path,
            self.offsets_path,
            word_counts,
            self.window_size,
            self.sample_threshold,
        )
        sampler = NegativeSampler(word_counts, self.negative_sampler_table_size)
        dataloader = DataLoader(
            dataset,
            sampler,
            batch_size=self.batch_size,
            num_negatives=self.num_negatives,
        )

        model = SkipGramModel(vocab_size, self.dim, self.initial_lr)

        val_dataloader = None
        if self.val_bin_path and self.val_bin_path.exists():
            val_dataset = MemmapDataset(
                self.val_bin_path,
                self.val_offsets_path,
                word_counts,
                self.window_size,
                self.sample_threshold,
                subsample=False,
            )
            val_dataloader = DataLoader(
                val_dataset,
                sampler,
                batch_size=self.batch_size,
                num_negatives=self.num_negatives,
            )

        corpus_size = np.memmap(self.bin_path, dtype=np.int32, mode="r").size

        surviving_ratio = 0.25
        approx_pairs_per_epoch = corpus_size * (self.window_size * 2) * surviving_ratio

        estimated_batches_per_epoch = max(
            1, int(approx_pairs_per_epoch / self.batch_size)
        )
        min_lr = self.initial_lr * 0.0001

        print("Starting training...")
        for epoch in range(self.epochs):
            print(f"\n--- Epoch {epoch + 1}/{self.epochs} ---")
            total_loss = 0
            batches = 0
            start_time = time.time()

            for centers, contexts, negatives in dataloader:
                batches += 1

                epoch_fraction = min(batches / estimated_batches_per_epoch, 1.0)

                progress = (epoch + epoch_fraction) / self.epochs

                progress = min(progress, 1.0)

                model.learning_rate = max(min_lr, self.initial_lr * (1 - progress))

                loss = model.train_step(centers, contexts, negatives)
                total_loss += loss

                if batches % 1000 == 0:
                    percent_done = epoch_fraction * 100
                    print(
                        f"Progress: {percent_done:6.2f}% | Loss: {total_loss / batches:.4f} | LR: {model.learning_rate:.6f}"
                    )

            estimated_batches_per_epoch = batches

            elapsed = time.time() - start_time
            print(
                f"Epoch {epoch + 1} finished in {elapsed:.2f}s | Train loss: {total_loss / batches:.4f} | Total batches: {batches}"
            )

            if val_dataloader:
                val_loss = 0
                val_batches = 0
                for centers, contexts, negatives in val_dataloader:
                    val_loss += model.compute_loss(centers, contexts, negatives)
                    val_batches += 1
                if val_batches > 0:
                    print(f"Val loss: {val_loss / val_batches:.4f}")

        np.save(self.embeddings_path, model.W_center)
        print(f"Training finished, saved to: {self.embeddings_path}")
