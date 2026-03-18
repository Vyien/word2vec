import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))


def cmd_preprocess(args: argparse.Namespace) -> None:
    from tokenizer import Tokenizer
    from preprocessor import Preprocessor

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    corpus = Path(args.corpus) if args.corpus else data_dir / "corpus.bin"
    offsets = Path(args.offsets) if args.offsets else data_dir / "offsets.npy"
    vocab = Path(args.vocab) if args.vocab else data_dir / "vocab.json"

    tokenizer = Tokenizer(min_count=args.min_count, pattern=args.pattern)
    preprocessor = Preprocessor(
        tokenizer, chunk_size=args.chunk_size, skip_pattern=args.skip_pattern
    )

    print(f"Preprocessing {args.input} ...")
    preprocessor.preprocess(
        input_path=Path(args.input),
        output_path=corpus,
        offsets_path=offsets,
        vocab_path=vocab,
    )
    print(f"Vocab size: {tokenizer.vocab_size}")

    if args.val_input:
        val_corpus_out = (
            Path(args.val_corpus) if args.val_corpus else data_dir / "corpus_val.bin"
        )
        val_offsets_out = (
            Path(args.val_offsets) if args.val_offsets else data_dir / "offsets_val.npy"
        )
        print(f"Encoding validation corpus {args.val_input} ...")
        preprocessor.encode_corpus(
            input_path=Path(args.val_input),
            output_path=val_corpus_out,
            offsets_path=val_offsets_out,
        )

    print("Done.")


def cmd_train(args: argparse.Namespace) -> None:
    from trainer import Trainer

    data_dir = Path(args.data_dir)
    corpus = Path(args.corpus) if args.corpus else data_dir / "corpus.bin"
    offsets = Path(args.offsets) if args.offsets else data_dir / "offsets.npy"
    vocab = Path(args.vocab) if args.vocab else data_dir / "vocab.json"
    embeddings = Path(args.embeddings) if args.embeddings else data_dir / "embeddings"

    val_bin = None
    val_off = None
    if args.val_corpus:
        val_bin = Path(args.val_corpus)
        val_off = (
            Path(args.val_offsets) if args.val_offsets else data_dir / "offsets_val.npy"
        )
    elif args.val:
        val_bin = data_dir / "corpus_val.bin"
        val_off = data_dir / "offsets_val.npy"

    if val_bin and not val_bin.exists():
        print(f"Warning: {val_bin} not found. Skipping validation.")
        val_bin = None
        val_off = None

    log_path = Path(args.log) if args.log else None

    trainer = Trainer(
        bin_path=corpus,
        offsets_path=offsets,
        vocab_path=vocab,
        embeddings_path=embeddings,
        dim=args.dim,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_negatives=args.num_negatives,
        window_size=args.window_size,
        sample_threshold=args.sample_threshold,
        negative_sampler_table_size=args.table_size,
        val_bin_path=val_bin,
        val_offsets_path=val_off,
        log_path=log_path,
    )

    trainer.train()


def cmd_infer(args: argparse.Namespace) -> None:
    from inference import Inference

    inf = Inference(Path(args.embeddings), Path(args.vocab))

    if args.analogy:
        if len(args.analogy) != 3:
            print("Error: --analogy requires exactly 3 words (a b c)")
            sys.exit(1)
        a, b, c = args.analogy
        results = inf.analogy(a, b, c, top_k=args.top_k)
    elif args.similar:
        results = inf.most_similar(args.similar, top_k=args.top_k)
    else:
        print("Error: provide --similar WORD or --analogy A B C")
        sys.exit(1)

    if isinstance(results, str):
        print(results)
    else:
        for word, score in results:
            print(f"  {word:20} {score:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="word2vec", description="Word2Vec CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # preprocess
    p = sub.add_parser("preprocess", help="Build vocabulary and encode corpus")
    p.add_argument("input", help="Training corpus text file")
    p.add_argument(
        "--data-dir", default="output", help="Output directory (default: output)"
    )
    p.add_argument(
        "--corpus",
        default=None,
        help="Output corpus path (default: <data-dir>/corpus.bin)",
    )
    p.add_argument(
        "--offsets",
        default=None,
        help="Output offsets path (default: <data-dir>/offsets.npy)",
    )
    p.add_argument(
        "--vocab",
        default=None,
        help="Output vocab path (default: <data-dir>/vocab.json)",
    )
    p.add_argument("--val-input", default=None, help="Validation corpus (optional)")
    p.add_argument(
        "--val-corpus",
        default=None,
        help="Output validation corpus path (default: <data-dir>/corpus_val.bin)",
    )
    p.add_argument(
        "--val-offsets",
        default=None,
        help="Output validation offsets path (default: <data-dir>/offsets_val.npy)",
    )
    p.add_argument(
        "--min-count", type=int, default=5, help="Min word frequency (default: 5)"
    )
    p.add_argument(
        "--pattern",
        default=r"[a-z0-9]+",
        help="Tokenization regex (default: [a-z0-9]+)",
    )
    p.add_argument(
        "--chunk-size", type=int, default=10000, help="Lines per chunk (default: 10000)"
    )
    p.add_argument(
        "--skip-pattern", default=r"^=", help="Lines to skip regex (default: ^=)"
    )
    p.set_defaults(func=cmd_preprocess)

    # train
    p = sub.add_parser("train", help="Train Word2Vec model")
    p.add_argument(
        "--data-dir", default="output", help="Preprocessed data dir (default: output)"
    )
    p.add_argument(
        "--corpus", default=None, help="Corpus path (default: <data-dir>/corpus.bin)"
    )
    p.add_argument(
        "--offsets", default=None, help="Offsets path (default: <data-dir>/offsets.npy)"
    )
    p.add_argument(
        "--vocab", default=None, help="Vocab path (default: <data-dir>/vocab.json)"
    )
    p.add_argument(
        "--embeddings",
        default=None,
        help="Embeddings output path (default: <data-dir>/embeddings)",
    )
    p.add_argument(
        "--val",
        action="store_true",
        help="Enable validation (uses <data-dir>/corpus_val.bin)",
    )
    p.add_argument(
        "--val-corpus",
        default=None,
        help="Validation corpus path (auto-enables validation)",
    )
    p.add_argument("--val-offsets", default=None, help="Validation offsets path")
    p.add_argument("--log", default=None, help="CSV log path")
    p.add_argument("--dim", type=int, default=100, help="Embedding dim (default: 100)")
    p.add_argument(
        "--lr", type=float, default=0.025, help="Learning rate (default: 0.025)"
    )
    p.add_argument("--epochs", type=int, default=3, help="Epochs (default: 3)")
    p.add_argument(
        "--batch-size", type=int, default=512, help="Batch size (default: 512)"
    )
    p.add_argument(
        "--num-negatives", type=int, default=5, help="Negative samples (default: 5)"
    )
    p.add_argument(
        "--window-size", type=int, default=2, help="Window size (default: 2)"
    )
    p.add_argument(
        "--sample-threshold",
        type=float,
        default=1e-3,
        help="Subsampling threshold (default: 1e-3)",
    )
    p.add_argument(
        "--table-size",
        type=int,
        default=10_000_000,
        help="Neg sampler table size (default: 10M)",
    )
    p.set_defaults(func=cmd_train)

    # infer
    p = sub.add_parser("infer", help="Query word embeddings")
    p.add_argument("embeddings", help="Embeddings .npy file")
    p.add_argument("vocab", help="Vocab .json file")
    p.add_argument("--similar", default=None, help="Find words similar to WORD")
    p.add_argument(
        "--analogy",
        nargs=3,
        metavar=("A", "B", "C"),
        default=None,
        help="Analogy: A is to B as C is to ?",
    )
    p.add_argument(
        "--top-k", type=int, default=10, help="Number of results (default: 10)"
    )
    p.set_defaults(func=cmd_infer)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
