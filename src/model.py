import numpy as np


class SkipGramModel:
    """Skip-gram model with Negative Sampling."""

    def __init__(self, vocab_size: int, embed_size: int, learning_rate: float):
        """Initializes the model architecture and embedding matrices."""
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.learning_rate = learning_rate

        self.W_center = (np.random.rand(vocab_size, embed_size) - 0.5) / embed_size
        self.W_context = np.zeros((vocab_size, embed_size))

    def _sigmoid(self, x, clip_size: int = 30):
        """Computes  sigmoid function."""
        x = np.clip(x, -clip_size, clip_size)
        return 1.0 / (1.0 + np.exp(-x))

    def forward(self, centers: np.ndarray, contexts: np.ndarray, negatives: np.ndarray):
        """Performs a forward pass to compute scores and loss for the batch."""
        center_vectors = self.W_center[centers]
        context_vectors = self.W_context[contexts]
        negative_vectors = self.W_context[negatives]

        scores_pos = np.sum(center_vectors * context_vectors, axis=1)
        probs_pos = self._sigmoid(scores_pos)

        # Yes you gonna need it everytime you look at this: https://numpy.org/doc/stable/reference/generated/numpy.einsum.html
        # b - batch size
        # e - embedding size
        # n - number of negatives
        scores_neg = np.einsum("be,bne->bn", center_vectors, negative_vectors)
        probs_neg = self._sigmoid(scores_neg)

        pos_loss = -np.log(probs_pos + 1e-10)
        neg_loss = -np.sum(np.log(1 - probs_neg + 1e-10), axis=1)
        loss = np.mean(pos_loss + neg_loss)

        return {
            "loss": loss,
            "centers": centers,
            "contexts": contexts,
            "negatives": negatives,
            "center_vectors": center_vectors,
            "context_vectors": context_vectors,
            "negative_vectors": negative_vectors,
            "error_pos": (probs_pos - 1).reshape(-1, 1),
            "error_neg": probs_neg,
        }

    def backward(self, cache: dict):
        """Calculates gradients and performs in-place step."""
        batch_size = cache["centers"].shape[0]

        error_pos = cache["error_pos"]
        error_neg = cache["error_neg"]
        center_vectors = cache["center_vectors"]
        context_vectors = cache["context_vectors"]
        negative_vectors = cache["negative_vectors"]

        grad_context = error_pos * center_vectors
        grad_negative = error_neg.reshape(batch_size, -1, 1) * center_vectors.reshape(
            batch_size, 1, -1
        )

        term_neg = np.einsum("bn,bne->be", error_neg, negative_vectors)
        grad_center = (error_pos * context_vectors) + term_neg

        np.add.at(self.W_center, cache["centers"], -self.learning_rate * grad_center)
        np.add.at(self.W_context, cache["contexts"], -self.learning_rate * grad_context)
        np.add.at(
            self.W_context,
            cache["negatives"].ravel(),
            -self.learning_rate * grad_negative.reshape(-1, self.embed_size),
        )

    def train_step(
        self, centers: np.ndarray, contexts: np.ndarray, negatives: np.ndarray
    ):
        """Executes a single forward-backward pass over a batch."""
        cache = self.forward(centers, contexts, negatives)
        self.backward(cache)
        return cache["loss"]

    def compute_loss(
        self, centers: np.ndarray, contexts: np.ndarray, negatives: np.ndarray
    ):
        """Computes the loss for a batch without updating any gradients."""
        return self.forward(centers, contexts, negatives)["loss"]
