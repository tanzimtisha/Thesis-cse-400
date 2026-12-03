"""Classical detectors: TF-IDF -> Logistic Regression and Linear SVM.

Both take raw claim strings (the single-claim "identical input" the brief
requires) and expose the sklearn fit/predict contract shared by every model in
this benchmark."""
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from config import TFIDF_NGRAM_RANGE, RANDOM_SEED

# Hash space for the vectoriser: 2**20 (~1.05M) buckets is far larger than the
# useful (1,2)-gram vocabulary, so collisions are negligible while memory stays
# fixed regardless of corpus size.
HASHING_N_FEATURES = 2 ** 20


def _tfidf_steps():
    """Fixed-memory TF-IDF as pipeline steps.

    We deliberately avoid TfidfVectorizer here: on the full ~116k-document corpus
    with (1,2)-grams it builds a multi-million-entry Python vocabulary and hit
    MemoryError while pruning features — worse under WSL2, which reserves a slice
    of the machine's RAM away from the Windows Python. HashingVectorizer streams
    each document into a fixed 2**20 hash space with no vocabulary dict, so peak
    memory is just the sparse matrix (tens of MB); TfidfTransformer then applies
    the same sublinear-TF IDF weighting the vectoriser used before."""
    return [
        ("hashing", HashingVectorizer(
            ngram_range=TFIDF_NGRAM_RANGE, alternate_sign=False,
            norm=None, n_features=HASHING_N_FEATURES, dtype=np.float32)),
        ("tfidf", TfidfTransformer(sublinear_tf=True)),
    ]


def build_lr_pipeline():
    return Pipeline([
        *_tfidf_steps(),
        # class_weight balanced: Poly-FEVER is ~60/40, so counter the majority
        # bias and make the detector actually flag the hallucinated (0) class.
        ("clf", LogisticRegression(
            max_iter=1000, random_state=RANDOM_SEED, C=1.0,
            class_weight="balanced")),
    ])


def build_svm_pipeline():
    return Pipeline([
        *_tfidf_steps(),
        ("clf", CalibratedClassifierCV(
            LinearSVC(max_iter=2000, random_state=RANDOM_SEED, C=1.0,
                      class_weight="balanced", dual=True))),
    ])


def train_classical_models(X_train, y_train, which=("Logistic Regression", "SVM")):
    models = {}
    if "Logistic Regression" in which:
        print("Training Logistic Regression...")
        lr = build_lr_pipeline()
        lr.fit(X_train, y_train)
        models["Logistic Regression"] = lr
        print("  Done.")
    if "SVM" in which:
        print("Training SVM (LinearSVC)...")
        svm = build_svm_pipeline()
        svm.fit(X_train, y_train)
        models["SVM"] = svm
        print("  Done.")
    return models
