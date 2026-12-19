"""engine/nlp_model.py: text featurizer (a separate module so joblib can un-pickle the saved classifier from any entry point)."""
import re

from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer


def clean(t):
    return re.sub(r"\s+", " ", str(t).lower()).strip()


class Featurizer:
    def __init__(self, word=True, char=True):
        self.word = TfidfVectorizer(preprocessor=clean, ngram_range=(1, 2), min_df=2, sublinear_tf=True) if word else None
        self.char = TfidfVectorizer(preprocessor=clean, analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=150000) if char else None

    def fit_transform(self, texts):
        return hstack([v.fit_transform(texts) for v in (self.word, self.char) if v is not None]).tocsr()

    def transform(self, texts):
        return hstack([v.transform(texts) for v in (self.word, self.char) if v is not None]).tocsr()
