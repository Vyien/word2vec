#!/usr/bin/env python3
import subprocess
import argparse
import concurrent.futures
from pathlib import Path
import os
import shutil


def run_preprocessing(input_file, val_file, data_dir):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python",
        "word2vec.py",
        "preprocess",
        input_file,
        "--data-dir",
        str(data_dir),
    ]
    if val_file:
        cmd.extend(["--val-input", val_file])

    print(f"========================================")
    print(f"Running Preprocessing...")
    print(f"Output Directory: {data_dir}")
    print(f"Command: {' '.join(cmd)}")
    print(f"========================================\n")

    result = subprocess.run(cmd)

    if result.returncode != 0:
        print("\n[ERROR] Preprocessing failed!")
        exit(1)

    print("\n[SUCCESS] Preprocessing completed.")


def run_single_experiment(config_idx, config, data_dir, exp_dir):
    data_dir = Path(data_dir)
    exp_dir = Path(exp_dir)

    exp_name = f"exp_{config_idx:02d}_" + "_".join(f"{k}{v}" for k, v in config.items())
    run_dir = exp_dir / exp_name
    run_dir.mkdir(parents=True, exist_ok=True)

    vocab_src = data_dir / "vocab.json"
    if vocab_src.exists():
        shutil.copy(vocab_src, run_dir / "vocab.json")

    embeddings_path = run_dir / "embeddings"
    log_path = run_dir / "log.csv"

    cmd = [
        "python",
        "-u",
        "word2vec.py",
        "train",
        "--data-dir",
        str(data_dir),
        "--embeddings",
        str(embeddings_path),
        "--log",
        str(log_path),
    ]

    val_corpus = data_dir / "corpus_val.bin"
    if val_corpus.exists():
        cmd.append("--val")

    for key, value in config.items():
        cmd.extend([f"--{key}", str(value)])

    print(f"[START] {exp_name} (tail -f {run_dir}/training_output.log)")

    with open(run_dir / "training_output.log", "w") as out_f:
        result = subprocess.run(cmd, stdout=out_f, stderr=subprocess.STDOUT, text=True)

    if result.returncode == 0:
        print(f"[DONE] {exp_name} successfully finished -> {run_dir}")
    else:
        print(f"[FAILED] {exp_name} - Return code: {result.returncode}")
        print(f"Check {run_dir}/training_output.log for details.")

    return config_idx, result.returncode


def main(input_file, val_file, data_dir, exp_dir, max_parallel):
    input_file = Path(input_file).resolve()
    if val_file:
        val_file = Path(val_file).resolve()

    if not input_file.exists():
        print(f"Error: Input file {input_file} does not exist.")
        exit(1)

    if val_file and not val_file.exists():
        print(f"Error: Validation file {val_file} does not exist.")
        exit(1)

    run_preprocessing(str(input_file), str(val_file) if val_file else None, data_dir)

    configurations = [
        {"dim": 100, "lr": 0.025, "window-size": 5, "epochs": 10},
        {"dim": 300, "lr": 0.025, "window-size": 5, "epochs": 10},
        {"dim": 100, "lr": 0.025, "window-size": 8, "epochs": 10},
        {"dim": 100, "lr": 0.025, "window-size": 2, "epochs": 10},
        {"dim": 100, "lr": 0.025, "window-size": 5, "num-negatives": 10, "epochs": 10},
        {"dim": 150, "lr": 0.05, "window-size": 5, "epochs": 10},
    ]

    print(
        f"\nStarting {len(configurations)} experiments using up to {max_parallel} parallel processes..."
    )
    print(f"Models and logs will be saved in separate folders inside '{exp_dir}/'\n")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_parallel) as executor:
        futures = {
            executor.submit(run_single_experiment, i, config, data_dir, exp_dir): i
            for i, config in enumerate(configurations)
        }

        for future in concurrent.futures.as_completed(futures):
            idx = futures[future]
            try:
                future.result()
            except Exception as exc:
                print(f"Experiment {idx} generated an exception: {exc}")

    print("\n========================================")
    print("All background experiments finished!")
    print(f"Results are available in: {Path(exp_dir).resolve()}")
    print("========================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Full Word2Vec Pipeline (Preprocess + Parallel Training)"
    )
    parser.add_argument("input", help="Training corpus text file to preprocess")
    parser.add_argument(
        "--val-input", default=None, help="Validation corpus text file (optional)"
    )
    parser.add_argument(
        "--data-dir",
        default="pipeline_data",
        help="Directory for preprocessed binary data (default: pipeline_data)",
    )
    parser.add_argument(
        "--exp-dir",
        default="pipeline_experiments",
        help="Directory for final trained models (default: pipeline_experiments)",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=2,
        help="Number of parallel training processes (default: 2)",
    )

    args = parser.parse_args()

    main(str(args.input), args.val_input, args.data_dir, args.exp_dir, args.jobs)
