"""
ai_engine.py
Reads a customer complaint (English, Hinglish or mixed) and decides its category:
    spoilage | late_delivery | missing_item | wrong_address

How it works (simple idea):
  1. We keep example complaints for each category (TRAINING_EXAMPLES).
  2. Every sentence is turned into a vector of numbers (an "embedding"). Similar sentences get similar vectors.
     We use TWO kinds of vectors and combine them:
        a) MEANING vectors from the multilingual model "paraphrase-multilingual-MiniLM-L12-v2"
           ("doodh phat gaya" and "milk was spoiled" end up close to each other)
        b) SPELLING vectors from character TF-IDF ("pighal", "pighla", "pigal" share letters)
           This also works completely offline, so it is our backup if the big model cannot be loaded.
  3. FAISS stores the vectors and quickly finds the 5 closest example sentences.
  4. The category with the most similarity wins. Confidence = winner's share of the total similarity.

Set the environment variable SYNERA_NLP=tfidf to skip the big model (useful offline).
"""
import os

import numpy as np

CATEGORIES = ["spoilage", "late_delivery", "missing_item", "wrong_address"]
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
MEANING_WEIGHT = 0.6      # how much the meaning model counts when it is available
SPELLING_WEIGHT = 0.4

TRAINING_EXAMPLES = {
    "spoilage": [
        "ice cream bilkul paani ban gayi", "doodh phat gaya", "ice cream poori pighal gayi",
        "kulfi paani ban gayi bhaiya", "frozen peas geele aur soft the", "packet geela hai aur ice cream kharab hai",
        "ice cream ka dabba soft aur pighla hua tha", "product kharab aaya, expiry nikal chuki thi",
        "momos gal gaye, bahut badbu aa rahi hai", "cold coffee garam aayi aur kharab ho gayi",
        "the ice cream arrived completely melted", "frozen food spoiled and smells bad",
        "curd khatta ho gaya hai, kharab smell aa rahi hai", "dessert melted aur packet leak ho raha tha",
        "the food was not frozen, it was rotten", "bread mein fungus lag gaya hai, expired tha",
    ],
    "late_delivery": [
        "rider 1 ghante se ghum raha hai", "delivery bahut late aayi", "order 45 min late aaya",
        "10 minute ka promise tha, 40 min lag gaye", "rider ka pata nahi, bahut der ho gayi",
        "very late delivery, still waiting", "khana thanda ho gaya itni der se aaya",
        "delivery time se bahut zyada lag gaya", "order abhi tak nahi pahuncha, kitna wait karu",
        "rider raste mein atka hua hai, delivery delayed", "late aaya order, refund do",
        "my order took more than an hour", "delivery boy ne itni der kar di",
        "app mein 10 min dikha tha par order ek ghante baad aaya", "still no delivery, rider ki location nahi badal rahi",
    ],
    "missing_item": [
        "2 cheezein kam hain bag mein", "item missing hai", "ek item missing hai bag mein",
        "milk packet nahi aaya order mein", "one item was missing from my order",
        "bread nahi mila, paise kat gaye", "order incomplete hai, 2 items kam hain", "received only 3 of 4 items",
        "eggs missing in the delivery", "ek saman kam aaya", "bag mein chips nahi the",
        "maine 5 cheezein mangayi thi, 4 aayi", "you forgot to pack my curd", "order mein se ek product gayab hai",
    ],
    "wrong_address": [
        "padosi ke ghar de diya", "galat address par de diya", "rider galat address pe chala gaya",
        "wrong address pe delivery gayi", "order mere ghar nahi pahuncha, galat location",
        "delivered to the wrong building", "rider ne kisi aur ke ghar de diya",
        "location pin wrong hai, rider lost ho gaya", "delivery neighbour ke paas chali gayi",
        "address sahi tha par rider doosri gali mein gaya", "order went to a different house",
        "rider ne galat flat mein parcel de diya", "rider ko mera ghar mila hi nahi aur wapas chala gaya",
        "parcel kisi aur ko de diya gaya, mujhe nahi mila",
    ],
}

# Sentences the AI has NEVER seen (12 per category). Used only to measure accuracy, precision, recall and F1.
TEST_SET = [
    ("frozen dessert pura melt ho gaya tha", "spoilage"), ("kulfi pighal ke bag mein beh gayi", "spoilage"),
    ("momos kharab nikle, smell aa rahi thi", "spoilage"), ("peas thawed and smelled off", "spoilage"),
    ("ice cream ka packet geela aur pighla tha", "spoilage"), ("doodh ka packet phula hua tha aur khatta nikla", "spoilage"),
    ("the frozen momos were warm and soggy", "spoilage"), ("ice cream cup khola to sab liquid ho chuka tha", "spoilage"),
    ("paneer kharab nikla, badbu aa rahi hai", "spoilage"), ("cold coffee ka pack leak ho gaya aur garam tha", "spoilage"),
    ("product expire ho chuka tha, date dekho", "spoilage"), ("yeh ice cream toh bilkul soup ban chuki hai", "spoilage"),
    ("bhai 50 minute late pahuncha order", "late_delivery"), ("delivery took forever, so late", "late_delivery"),
    ("rider abhi tak nahi aaya, bahut der ho gayi", "late_delivery"), ("order was delayed by an hour", "late_delivery"),
    ("promise 10 min ka tha par 35 min lage", "late_delivery"), ("itna wait karaya, late delivery", "late_delivery"),
    ("rider ek ghante se mere area mein chakkar laga raha hai", "late_delivery"),
    ("why is my delivery so slow, 40 minutes already", "late_delivery"),
    ("order bahut der se aaya, sab kuch thanda ho gaya", "late_delivery"),
    ("rider stuck in traffic, delivery bahut delay hui", "late_delivery"),
    ("abhi tak delivery nahi mili, kab aayegi", "late_delivery"),
    ("delivery late hui, 10 minute wala promise jhootha tha", "late_delivery"),
    ("curd nahi mila, bag mein sirf bread tha", "missing_item"), ("two items were missing in my order", "missing_item"),
    ("order mein ek item kam tha", "missing_item"), ("eggs nahi aaye, paise kat gaye", "missing_item"),
    ("chips missing from the bag", "missing_item"), ("ek cheez missing hai order mein", "missing_item"),
    ("3 mein se sirf 2 packet mile, ek nahi aaya", "missing_item"), ("my order was incomplete, rice packet not there", "missing_item"),
    ("bag kholkar dekha to doodh gayab tha", "missing_item"), ("order mein se ek saman nahi aaya, bill poora laga hai", "missing_item"),
    ("they did not pack the frozen peas", "missing_item"), ("ek item chhut gaya packing mein", "missing_item"),
    ("rider ne galat address par order de diya", "wrong_address"), ("order delivered to wrong flat", "wrong_address"),
    ("galat location pe chala gaya delivery boy", "wrong_address"), ("rider could not find my address and left", "wrong_address"),
    ("delivery neighbour ko de di gayi", "wrong_address"), ("galat ghar mein order chhod diya", "wrong_address"),
    ("mera parcel doosri building mein rakh diya", "wrong_address"), ("delivery boy ne dusre block mein jaake bag de diya", "wrong_address"),
    ("pin location sahi thi phir bhi rider kisi aur gali mein chala gaya", "wrong_address"),
    ("order was handed over to someone else at a different address", "wrong_address"),
    ("address galat jagah dikha, order wahan chala gaya", "wrong_address"),
    ("rider ne bina poochhe kisi aur ke gate par chhod diya", "wrong_address"),
]

# ---- things filled in by load_model() ----
backend_name = "not loaded"
_labels = []          # category of every training sentence, same order as the indexes
_sources = []         # list of (weight, encode_function, index): one entry per kind of vector
_metrics_cache = None


def _normalize(vectors):
    """Make every vector length 1, so 'dot product' = 'cosine similarity'."""
    vectors = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return vectors / norms


class VectorIndex:
    """Finds the closest stored vectors. Uses FAISS; if FAISS is not installed, plain numpy does the same job."""

    def __init__(self, vectors):
        self.vectors = vectors
        self.faiss_index = None
        try:
            import faiss
            self.faiss_index = faiss.IndexFlatIP(vectors.shape[1])   # IP = inner product = cosine (vectors have length 1)
            self.faiss_index.add(vectors)
        except Exception as error:
            print("[AI] FAISS not available (%s). Using numpy search instead." % error)

    def search(self, vector, k):
        k = min(k, len(self.vectors))
        if self.faiss_index is not None:
            similarities, positions = self.faiss_index.search(vector, k)
            return similarities[0], positions[0]
        scores = (self.vectors @ vector.T).ravel()
        positions = np.argsort(-scores)[:k]
        return scores[positions], positions


def load_model(semantic_encoder=None):
    """Build the indexes and (re)measure quality. Called once at start-up.
    semantic_encoder: only for tests; a function that turns sentences into vectors instead of the big model."""
    global backend_name, _labels, _sources, _metrics_cache

    texts, _labels = [], []
    for category, examples in TRAINING_EXAMPLES.items():
        for sentence in examples:
            texts.append(sentence)
            _labels.append(category)
    _sources = []
    _metrics_cache = None
    names = []

    # (a) meaning vectors from the multilingual model (optional)
    encode_meaning = (lambda sentences: _normalize(semantic_encoder(list(sentences)))) if semantic_encoder else None
    if encode_meaning is None and os.getenv("SYNERA_NLP", "auto").lower() != "tfidf":
        try:
            from sentence_transformers import SentenceTransformer
            print("[AI] Loading %s (the first run downloads about 470 MB) ..." % MODEL_NAME)
            model = SentenceTransformer(MODEL_NAME)
            encode_meaning = lambda sentences: _normalize(model.encode(list(sentences)))
        except Exception as error:
            print("[AI] Multilingual model not available (%s). Using the offline backup only." % str(error)[:120])
    if encode_meaning is not None:
        _sources.append((MEANING_WEIGHT, encode_meaning, VectorIndex(_normalize(encode_meaning(texts)))))
        names.append(MODEL_NAME if semantic_encoder is None else "test encoder")

    # (b) spelling vectors from character n-grams (always available, works offline)
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    vectorizer.fit(texts)
    encode_spelling = lambda sentences: _normalize(vectorizer.transform(list(sentences)).toarray())
    weight = SPELLING_WEIGHT if names else 1.0
    _sources.append((weight, encode_spelling, VectorIndex(encode_spelling(texts))))
    names.append("char TF-IDF")

    faiss_used = all(source[2].faiss_index is not None for source in _sources)
    backend_name = " + ".join(names) + (" (FAISS)" if faiss_used else " (numpy)")
    result = evaluate()
    print("[AI] Ready: %s | accuracy %.0f%% on %d unseen sentences" % (backend_name, result["accuracy"] * 100, result["n"]))


def category_scores(sentence, k=5):
    """Add up the similarity of the k closest examples, per category (and per kind of vector)."""
    scores = {category: 0.0 for category in CATEGORIES}
    for weight, encode, index in _sources:
        similarities, positions = index.search(encode([sentence]), k)
        for similarity, position in zip(similarities, positions):
            scores[_labels[position]] += weight * max(float(similarity), 0.0)
    return scores


def classify(sentence):
    """Return (category, confidence) for one complaint."""
    scores = category_scores(str(sentence).lower().strip()[:300] or "empty")
    best = max(scores, key=scores.get)
    total = sum(scores.values())
    return best, round(scores[best] / total, 2) if total > 0 else 0.0


def evaluate():
    """Accuracy plus precision, recall and F1 for every category, measured on TEST_SET."""
    global _metrics_cache
    predictions = [(text, truth, classify(text)[0]) for text, truth in TEST_SET]
    per_category = {}
    for category in CATEGORIES:
        tp = sum(1 for _, truth, guess in predictions if truth == category and guess == category)
        fp = sum(1 for _, truth, guess in predictions if truth != category and guess == category)
        fn = sum(1 for _, truth, guess in predictions if truth == category and guess != category)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_category[category] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    accuracy = sum(1 for _, truth, guess in predictions if truth == guess) / len(predictions)
    _metrics_cache = {"n": len(predictions), "accuracy": accuracy, "per_category": per_category,
                      "macro_f1": sum(v["f1"] for v in per_category.values()) / len(CATEGORIES),
                      "predictions": predictions, "backend": backend_name}
    return _metrics_cache


def get_metrics():
    return _metrics_cache or evaluate()


# Kept for backend.py / app.py: a plain number between 0 and 1
def get_accuracy():
    return get_metrics()["accuracy"]
