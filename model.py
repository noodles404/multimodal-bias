"""Shared feature definitions for evaluation and inference."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NAMES = ['tfidf', 'text', 'image', 'concat', 'interaction']


def design(name, captions, text, image):
    if name == 'tfidf':
        return np.asarray(captions)
    if name == 'text':
        return text
    if name == 'image':
        return image
    if name == 'concat':
        return np.hstack([text, image])
    if name == 'interaction':
        return np.hstack([text, image, text * image])
    raise ValueError(name)


def classifier(name, strength, balance):
    if name == 'tfidf':
        transform = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)
    else:
        transform = StandardScaler()
    return make_pipeline(transform, LogisticRegression(
        C=strength, class_weight=balance, max_iter=2000, random_state=42))


def score(bundle, inputs):
    return bundle['estimator'].predict_proba(inputs)[:, 1]
