import numpy as np


def average_word_embeddings(tokens, model):
    vectors = [
        model[word]
        for word in tokens
        if word in model
    ]

    if len(vectors) == 0:
        return np.zeros(model.vector_size)
    
    return np.mean(vectors, axis=0)