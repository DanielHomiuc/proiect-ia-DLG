"""
nlp_classification.py - NLP Text Classification for Lab 12.

Three English datasets loaded from local files (no internet required):
    1. SMS Spam Collection  - binary: ham / spam
       File: data/SMSSpamCollection (tab-separated)

    2. AG News              - 4 categories: World, Sports, Business, Sci/Tech
       File: data/ag_news.csv (CSV: label, title, description)

    3. IMDb Reviews         - binary sentiment: positive / negative
       Files: data/aclImdb/train/pos/*.txt and data/aclImdb/train/neg/*.txt

Four classifiers compared on each dataset:
    - Naive Bayes (MultinomialNB)
    - Linear SVM (LinearSVC)
    - Logistic Regression
    - Random Forest

TF-IDF vectorizer with parametrizable ngram_range and max_features.
All plots saved to outputs/.

Usage:
    python nlp_classification.py
    python nlp_classification.py --dataset sms
    python nlp_classification.py --dataset agnews --ngram 1 2 --max-features 10000
    python nlp_classification.py --dataset imdb
"""

import argparse
import os
import time
import csv
import random
import zipfile
import tarfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# Paths
DATA_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Dataset loaders ───────────────────────────────────────────────────────────

def _load_sms() -> tuple[list[str], list[int], list[str]]:
    """Loads SMS Spam Collection from data/SMSSpamCollection.

    Format: tab-separated, first column is label (ham/spam), second is text.

    Returns:
        Tuple (texts, labels, class_names). Labels: 0=ham, 1=spam.
    """
    path = os.path.join(DATA_DIR, 'SMSSpamCollection')

    # Also try inside zip
    if not os.path.exists(path):
        zip_path = os.path.join(DATA_DIR, 'smsspamcollection.zip')
        if os.path.exists(zip_path):
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extract('SMSSpamCollection', DATA_DIR)

    texts, labels = [], []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t', 1)
            if len(parts) != 2:
                continue
            label_str, text = parts
            labels.append(0 if label_str == 'ham' else 1)
            texts.append(text)

    print(f"  SMS Spam: {len(texts)} messages loaded.")
    return texts, labels, ['ham', 'spam']


def _load_agnews() -> tuple[list[str], list[int], list[str]]:
    """Loads AG News from data/ag_news.csv.

    Format: CSV with columns (class_index, title, description).
    class_index: 1=World, 2=Sports, 3=Business, 4=Sci/Tech.
    We combine title + description as the text.
    Sample 2000 per class for speed.

    Returns:
        Tuple (texts, labels, class_names). Labels: 0-3.
    """
    path = os.path.join(DATA_DIR, 'ag_news.csv')
    class_names = ['World', 'Sports', 'Business', 'Sci/Tech']

    per_class: dict[int, list[str]] = {0: [], 1: [], 2: [], 3: []}
    with open(path, encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 3:
                continue
            try:
                cls = int(row[0]) - 1  # convert 1-4 to 0-3
            except ValueError:
                continue
            if cls not in per_class:
                continue
            text = row[1].strip() + ' ' + row[2].strip()
            per_class[cls].append(text)

    random.seed(42)
    texts, labels = [], []
    for cls_id, txts in per_class.items():
        sampled = random.sample(txts, min(2000, len(txts)))
        texts.extend(sampled)
        labels.extend([cls_id] * len(sampled))

    print(f"  AG News: {len(texts)} articles loaded ({len(per_class)} classes).")
    return texts, labels, class_names


def _load_imdb() -> tuple[list[str], list[int], list[str]]:
    """Loads IMDb reviews from data/aclImdb/train/pos/ and neg/.

    Each review is a separate .txt file.
    Samples up to 2500 per class for speed.

    Returns:
        Tuple (texts, labels, class_names). Labels: 0=negative, 1=positive.
    """
    base = os.path.join(DATA_DIR, 'aclImdb', 'train')

    # Extract tar if needed
    if not os.path.exists(base):
        tar_path = os.path.join(DATA_DIR, 'aclImdb_v1_tar.gz')
        if os.path.exists(tar_path):
            print("  Extracting IMDb archive (this may take a moment)...")
            with tarfile.open(tar_path, 'r:gz') as t:
                t.extractall(DATA_DIR)

    texts, labels = [], []
    for label_id, folder in [(0, 'neg'), (1, 'pos')]:
        folder_path = os.path.join(base, folder)
        files = os.listdir(folder_path)
        random.seed(42)
        sampled = random.sample(files, min(2500, len(files)))
        for fname in sampled:
            with open(os.path.join(folder_path, fname), encoding='utf-8') as f:
                texts.append(f.read().strip())
            labels.append(label_id)

    print(f"  IMDb: {len(texts)} reviews loaded.")
    return texts, labels, ['negative', 'positive']


DATASETS = {
    'sms':    ('SMS Spam Collection',  _load_sms),
    'agnews': ('AG News (4 classes)',   _load_agnews),
    'imdb':   ('IMDb Sentiment',        _load_imdb),
}


# ── Pipeline ──────────────────────────────────────────────────────────────────

def construieste_pipeline(
    clasificator,
    ngram_range: tuple[int, int] = (1, 1),
    max_features: int | None = None,
) -> Pipeline:
    """Builds a TF-IDF + classifier sklearn Pipeline.

    Args:
        clasificator: Any sklearn-compatible classifier.
        ngram_range: N-gram range for TfidfVectorizer.
        max_features: Maximum vocabulary size (None = unlimited).

    Returns:
        Configured sklearn Pipeline.
    """
    return Pipeline([
        ('tfidf', TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            stop_words='english',
            sublinear_tf=True,
        )),
        ('clf', clasificator),
    ])


# ── Evaluation ────────────────────────────────────────────────────────────────

def evalueaza_model(
    pipeline: Pipeline,
    X_train, X_test, y_train, y_test,
    class_names: list[str],
    verbose: bool = True,
) -> tuple[float, list[int], float]:
    """Trains and evaluates a pipeline.

    Args:
        pipeline: Sklearn Pipeline.
        X_train, X_test: Text lists.
        y_train, y_test: Label lists.
        class_names: Class name strings.
        verbose: Print classification report.

    Returns:
        Tuple (accuracy, predictions, elapsed_seconds).
    """
    t0 = time.time()
    pipeline.fit(X_train, y_train)
    elapsed = time.time() - t0
    pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, pred)
    if verbose:
        print(f"  Accuracy: {acc:.4f} | Train time: {elapsed:.2f}s")
        print(classification_report(y_test, pred, target_names=class_names))
    return acc, list(pred), elapsed


# ── Plots ─────────────────────────────────────────────────────────────────────

def _save(fig, name: str) -> None:
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_confusion_matrix(y_test, pred, class_names, titlu):
    cm = confusion_matrix(y_test, pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, colorbar=True, cmap='Blues')
    ax.set_title(titlu)
    plt.xticks(rotation=25, ha='right')
    plt.tight_layout()
    _save(fig, f"cm_{titlu[:30].replace(' ', '_')}.png")


def plot_comparison(clf_names, accs, times, dataset_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(clf_names)))
    bars1 = ax1.bar(clf_names, accs, color=colors, edgecolor='black', alpha=0.85)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Classifier accuracy")
    for bar, v in zip(bars1, accs):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                 f"{v:.3f}", ha='center', va='bottom', fontsize=9)
    bars2 = ax2.bar(clf_names, times, color=colors, edgecolor='black', alpha=0.85)
    ax2.set_ylabel("Train time (s)")
    ax2.set_title("Training time")
    for bar, v in zip(bars2, times):
        ax2.text(bar.get_x() + bar.get_width() / 2, v * 1.01,
                 f"{v:.2f}s", ha='center', va='bottom', fontsize=9)
    plt.suptitle(f"Classifier comparison — {dataset_name}", fontsize=12, fontweight='bold')
    plt.tight_layout()
    _save(fig, f"clf_comparison_{dataset_name.replace(' ', '_')[:25]}.png")


def plot_ngram_study(ngram_configs, accs, dataset_name):
    labels = [str(c) for c in ngram_configs]
    colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, accs, color=colors, edgecolor='black', alpha=0.85)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("ngram_range")
    ax.set_ylabel("Accuracy (LinearSVC)")
    ax.set_title(f"ngram_range study — {dataset_name}")
    for bar, v in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                f"{v:.3f}", ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    _save(fig, f"ngram_study_{dataset_name.replace(' ', '_')[:25]}.png")


def plot_features_study(feature_values, accs, dataset_name):
    labels = [str(v) if v is not None else 'all' for v in feature_values]
    colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, accs, color=colors, edgecolor='black', alpha=0.85)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("max_features")
    ax.set_ylabel("Accuracy (LinearSVC)")
    ax.set_title(f"max_features study — {dataset_name}")
    for bar, v in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                f"{v:.3f}", ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    _save(fig, f"features_study_{dataset_name.replace(' ', '_')[:25]}.png")


def plot_datasets_summary(dataset_names, best_accs, best_clfs):
    colors = ['steelblue', 'seagreen', 'darkorange']
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(dataset_names, best_accs, color=colors, edgecolor='black', alpha=0.85)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Best accuracy")
    ax.set_title("Best accuracy per dataset (Lab 12 NLP)")
    for bar, acc, clf in zip(bars, best_accs, best_clfs):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 0.01,
                f"{acc:.3f}\n({clf})", ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    _save(fig, "nlp_datasets_summary.png")


# ── Main pipeline ─────────────────────────────────────────────────────────────

CLASSIFIERS = {
    'Naive Bayes':     MultinomialNB(),
    'LinearSVC':       LinearSVC(max_iter=2000),
    'Log. Regression': LogisticRegression(max_iter=1000, solver='saga'),
    'Random Forest':   RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42),
}

NGRAM_CONFIGS  = [(1, 1), (1, 2), (2, 2), (1, 3)]
FEATURE_VALUES = [500, 1000, 5000, 10000, None]


def run_dataset(
    dataset_key: str,
    ngram_range: tuple[int, int] = (1, 1),
    max_features: int | None = None,
) -> tuple[float, str]:
    """Runs full classification pipeline on a single dataset.

    Args:
        dataset_key: One of 'sms', 'agnews', 'imdb'.
        ngram_range: N-gram range for TF-IDF.
        max_features: Max vocabulary size.

    Returns:
        Tuple (best_accuracy, best_classifier_name).
    """
    name, loader = DATASETS[dataset_key]
    print(f"\n{'='*60}")
    print(f" Dataset: {name}")
    print(f" ngram_range={ngram_range}  max_features={max_features}")
    print(f"{'='*60}")

    texts, labels, class_names = loader()
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)} | Classes: {class_names}\n")

    accs, times_clf, results = [], [], []
    best_pred, best_acc, best_name = None, 0.0, ''

    for clf_name, clf in CLASSIFIERS.items():
        print(f"--- {clf_name} ---")
        pipeline = construieste_pipeline(clf, ngram_range, max_features)
        acc, pred, t = evalueaza_model(
            pipeline, X_train, X_test, y_train, y_test, class_names
        )
        accs.append(acc)
        times_clf.append(t)
        results.append((acc, pred, clf_name))
        if acc > best_acc:
            best_acc = acc
            best_pred = pred
            best_name = clf_name

    plot_comparison(list(CLASSIFIERS.keys()), accs, times_clf, name)
    if best_pred is not None:
        plot_confusion_matrix(y_test, best_pred, class_names,
                              f"{name} - {best_name}")

    print(f"\n--- ngram_range study (LinearSVC) ---")
    ngram_accs = []
    for ng in NGRAM_CONFIGS:
        pipe = construieste_pipeline(LinearSVC(max_iter=2000), ng, max_features)
        a, _, _ = evalueaza_model(
            pipe, X_train, X_test, y_train, y_test, class_names, verbose=False
        )
        ngram_accs.append(a)
        print(f"  ngram_range={ng}  acc={a:.4f}")
    plot_ngram_study(NGRAM_CONFIGS, ngram_accs, name)

    print(f"\n--- max_features study (LinearSVC) ---")
    feat_accs = []
    for mf in FEATURE_VALUES:
        pipe = construieste_pipeline(LinearSVC(max_iter=2000), ngram_range, mf)
        a, _, _ = evalueaza_model(
            pipe, X_train, X_test, y_train, y_test, class_names, verbose=False
        )
        feat_accs.append(a)
        lbl = str(mf) if mf else 'all'
        print(f"  max_features={lbl:<7}  acc={a:.4f}")
    plot_features_study(FEATURE_VALUES, feat_accs, name)

    print(f"\nBest classifier: {best_name} | Accuracy: {best_acc:.4f}")
    return best_acc, best_name


def main() -> None:
    parser = argparse.ArgumentParser(description="NLP Classification - Lab 12")
    parser.add_argument('--dataset', choices=['sms', 'agnews', 'imdb', 'all'],
                        default='all')
    parser.add_argument('--ngram', nargs=2, type=int, default=[1, 1],
                        metavar=('MIN', 'MAX'))
    parser.add_argument('--max-features', type=int, default=None)
    args = parser.parse_args()

    ngram = tuple(args.ngram)
    mf = args.max_features
    targets = ['sms', 'agnews', 'imdb'] if args.dataset == 'all' else [args.dataset]

    summary_names, summary_accs, summary_clfs = [], [], []
    for key in targets:
        acc, clf_name = run_dataset(key, ngram_range=ngram, max_features=mf)
        summary_names.append(DATASETS[key][0])
        summary_accs.append(acc)
        summary_clfs.append(clf_name)

    if len(targets) > 1:
        plot_datasets_summary(summary_names, summary_accs, summary_clfs)

    print("\nAll done. See outputs/ for plots.")


if __name__ == '__main__':
    main()