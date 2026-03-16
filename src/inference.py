import numpy as np
from pathlib import Path
from tokenizer import Tokenizer

class Inference:
    def __init__(self, embeddings_path: Path, vocab_path: Path):
        self.tokenizer = Tokenizer()
        self.tokenizer.load_vocab(vocab_path)

        weights = np.load(embeddings_path)
        
        norm = np.linalg.norm(weights, axis=1, keepdims=True)
        self.embeddings = weights / (norm + 1e-9) 

    def get_vector(self, word: str):
        idx = self.tokenizer.word2idx.get(word)
        if idx is None:
            return None
        return self.embeddings[idx]

    def most_similar(self, word: str, top_k: int = 5):
        v = self.get_vector(word)
        if v is None:
            return f"Word '{word}' doesn't exists in the dictionary"

        similarities = np.dot(self.embeddings, v)
        
        nearest_indices = np.argsort(similarities)[::-1]
        
        results = []
        for i in nearest_indices:
            if self.tokenizer.idx2word[i] == word:
                continue
            
            results.append((self.tokenizer.idx2word[i], similarities[i]))
            if len(results) >= top_k:
                break
        
        return results

    def analogy(self, a: str, b: str, c: str, top_k: int = 5):
        va = self.get_vector(a)
        vb = self.get_vector(b)
        vc = self.get_vector(c)

        if va is None or vb is None or vc is None:
            return "One of the words does not exists in the vocabulary!"

        target_v = vc + (vb - va)
        
        target_v /= (np.linalg.norm(target_v) + 1e-9)

        similarities = np.dot(self.embeddings, target_v)
        nearest_indices = np.argsort(similarities)[::-1]

        input_words = {a, b, c}
        results = []
        for i in nearest_indices:
            word = self.tokenizer.idx2word[i]
            if word in input_words:
                continue
            
            results.append((word, similarities[i]))
            if len(results) >= top_k:
                break
        
        return results