import numpy as np
from _collections_abc import Iterable
from negativesampler import NegativeSampler


class DataLoader:
    def __init__(
        self,
        dataset: Iterable,
        negative_sampler: NegativeSampler,
        batch_size: int = 512,
        num_negatives: int = 5,
    ):
        self.dataset = dataset
        self.negative_sampler = negative_sampler
        self.batch_size = batch_size
        self.num_negatives = num_negatives

    def __iter__(self):
        centers = []
        contexts = []

        for center_word, context_word in self.dataset:
            centers.append(center_word)
            contexts.append(context_word)

            if len(centers) == self.batch_size:
                centers_batch = np.array(centers, dtype=np.int32)
                contexts_batch = np.array(contexts, dtype=np.int32)

                total_needed = self.batch_size * self.num_negatives
                neg_samples = self.negative_sampler.sample(total_needed)

                neg_samples = neg_samples.reshape(self.batch_size, self.num_negatives)

                yield centers_batch, contexts_batch, neg_samples

                centers, contexts = [], []

        if centers:
            curr_size = len(centers)
            centers_batch = np.array(centers, dtype=np.int32)
            contexts_batch = np.array(contexts, dtype=np.int32)

            neg_samples = self.negative_sampler.sample(curr_size * self.num_negatives)
            neg_samples = neg_samples.reshape(curr_size, self.num_negatives)

            yield centers_batch, contexts_batch, neg_samples
