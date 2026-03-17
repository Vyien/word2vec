import csv
import time
import numpy as np
from pathlib import Path


from tokenizer import Tokenizer
from dataset import MemmapDataset
from negativesampler import NegativeSampler
from dataloader import DataLoader
from model import SkipGramModel


class Trainer:
    """Trains Word2Vec model with optional validation and CSV logging."""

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
        log_path: Path = None,
    ) -> None:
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

        self.log_path = log_path

    def train(self) -> None:
        """Run the full training loop."""
        if not self.bin_path.exists():
            raise FileNotFoundError(
                f"Missing file {self.bin_path}. First run preprocessor"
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

        csv_file = None
        csv_writer = None
        if self.log_path:
            csv_file = open(self.log_path, "w", newline="")
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(
                [
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "examples_per_sec",
                    "elapsed_sec",
                    "learning_rate",
                ]
            )

        print("Starting training...")
        for epoch in range(self.epochs):
            print(f"\n--- Epoch {epoch + 1}/{self.epochs} ---")
            total_loss = 0.0
            batches = 0
            start_time = time.time()

            for centers, contexts, negatives in dataloader:
                batches += 1

                epoch_fraction = min(batches / estimated_batches_per_epoch, 1.0)

                progress = min((epoch + epoch_fraction) / self.epochs, 1.0)

                model.learning_rate = max(min_lr, self.initial_lr * (1 - progress))

                loss = model.train_step(centers, contexts, negatives)
                total_loss += loss

                if batches % 1000 == 0:
                    elapsed_so_far = time.time() - start_time
                    total_examples = batches * self.batch_size
                    current_eps = total_examples / elapsed_so_far
                    percent_done = epoch_fraction * 100
                    print(
                        f"Progress: {percent_done:6.2f}% | Loss: {total_loss / batches:.4f} | LR: {model.learning_rate:.6f} | {current_eps:.0f} ex/s"
                    )

            estimated_batches_per_epoch = batches

            elapsed = time.time() - start_time
            train_loss = total_loss / batches
            total_examples = batches * self.batch_size
            examples_per_sec = total_examples / elapsed

            print(
                f"Epoch {epoch + 1} finished in {elapsed:.2f}s | Train loss: {train_loss:.4f} | {examples_per_sec:,.0f} examples/sec"
            )

            if val_dataloader:
                val_loss = 0.0
                val_batches = 0
                for centers, contexts, negatives in val_dataloader:
                    val_loss += model.compute_loss(centers, contexts, negatives)
                    val_batches += 1
                val_loss_avg = val_loss / val_batches if val_batches > 0 else None
                if val_loss_avg is not None:
                    print(f"Val loss: {val_loss_avg:.4f}")
            else:
                val_loss_avg = None

            if csv_writer:
                csv_writer.writerow(
                    [
                        epoch + 1,
                        f"{train_loss:.6f}",
                        f"{val_loss_avg:.6f}" if val_loss_avg is not None else "",
                        f"{examples_per_sec:.0f}",
                        f"{elapsed:.2f}",
                        f"{model.learning_rate:.8f}",
                    ]
                )
                csv_file.flush()

        if csv_file:
            csv_file.close()

        path = str(self.embeddings_path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.save(f"{path}_center", model.W_center)
        np.save(f"{path}_context", model.W_context)
        np.save(f"{path}_combined", (model.W_center + model.W_context) / 2)

        print(
            f"Training finished, embeddings saved to: {path}_[center|context|combined].npy"
        )
