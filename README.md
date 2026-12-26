# word2vec in pure NumPy

word2vec turns words into vectors, so that words used in similar contexts end up close to each other. This project implements its Skip-gram variant with Negative Sampling from scratch, following the original papers ([Mikolov et al., 2013a](https://arxiv.org/abs/1301.3781), [2013b](https://arxiv.org/abs/1310.4546)): the whole pipeline from raw text to a trained model you can query, with hand-derived gradients and no ML framework.

The included model was trained for 10 epochs on WikiText-103 (about 100 million words of Wikipedia). It has 163,320 words with 150 dimensions each.

> **Task:** Implement the core training loop of word2vec in pure NumPy (no PyTorch / TensorFlow or other ML frameworks): forward pass, loss, gradients, and parameter updates for a standard word2vec variant.

## Results

My goal was to make `king + woman - man = queen` from the [first paper](https://arxiv.org/abs/1301.3781) work, and it does:

```bash
python word2vec.py infer model/embeddings_combined.npy model/vocab.json --analogy king woman man
  queen                0.6737
  regnant              0.6505
  consort              0.6236
```

Words similar to `war`:

```bash
python word2vec.py infer model/embeddings_combined.npy model/vocab.json --similar war
  outbreak             0.6947
  civil                0.6346
  hostilities          0.5884
```

## How it works

For each word, the model learns to tell the words that really appear next to it from random ones:

```
loss = -log σ(center · context) - Σ log σ(-center · negative)
```

1. **Preprocessing** (`tokenizer.py`, `preprocessor.py`): builds the vocabulary, drops rare words and saves the corpus as a binary file of word ids.
2. **Training pairs** (`dataset.py`): reads that file through `np.memmap`, so the corpus does not have to fit in memory. Very frequent words like `the` are randomly skipped, and the window size is drawn anew for each word, so closer neighbours count more.
3. **Negative samples** (`negativesampler.py`, `dataloader.py`): draws random words with probability proportional to `count^0.75`, as in the [second paper](https://arxiv.org/abs/1310.4546), from a precomputed table.
4. **Model** (`model.py`): two embedding matrices, one for center words and one for context words, with vectorized forward and backward passes. `np.add.at` applies the updates, so a word that repeats in a batch gets all of its gradients.
5. **Training loop** (`trainer.py`): SGD with a linearly decaying learning rate, optional validation loss and a CSV log.
6. **Queries** (`inference.py`): cosine similarity for similar words and analogies.

## Setup

Requires Python 3.13, [uv](https://docs.astral.sh/uv/) and [Git LFS](https://git-lfs.github.com/) (for the trained model).

```bash
git lfs install && git lfs pull
uv sync
source .venv/bin/activate
python dataset_downloader.py   # only needed for training
```

## Usage

### 1. Preprocess
Turns raw text into `corpus.bin`, `offsets.npy` and `vocab.json`.

```bash
python word2vec.py preprocess data/wiki.train.tokens \
    --data-dir output --val-input data/wiki.valid.tokens --min-count 5
```

### 2. Train
`--val` uses the validation data from the previous step.

```bash
python word2vec.py train --data-dir output --embeddings output/my_embeddings \
    --dim 100 --lr 0.025 --window-size 5 --epochs 3 --val
```

`run_pipeline.py` preprocesses the data and trains several configurations in parallel.

### 3. Query
```bash
python word2vec.py infer output/my_embeddings_combined.npy output/vocab.json --similar war --top-k 5
python word2vec.py infer output/my_embeddings_combined.npy output/vocab.json --analogy king woman man
```

## References

- T. Mikolov, K. Chen, G. Corrado, J. Dean. [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781), 2013. Introduces Skip-gram.
- T. Mikolov, I. Sutskever, K. Chen, G. Corrado, J. Dean. [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546), 2013. Adds negative sampling and subsampling of frequent words.
