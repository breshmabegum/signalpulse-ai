"""Semantic text clustering, keyword labeling, and 2D projection for customer signals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from src.schemas import SignalTicket


@dataclass
class ClusteringOutput:
    """Outputs produced by the signal clustering stage."""

    labels: np.ndarray
    coords_2d: np.ndarray
    silhouette: float
    cluster_keywords: dict[int, list[str]]
    cluster_names: dict[int, str]


def _build_vectorizer(n_samples: int) -> TfidfVectorizer:
    min_df = 2 if n_samples >= 12 else 1
    return TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        min_df=min_df,
        max_df=0.85,
        max_features=3000,
        sublinear_tf=True,
    )


def _extract_cluster_keywords(
    tfidf_matrix,
    feature_names: np.ndarray,
    labels: np.ndarray,
    top_k: int = 5,
) -> tuple[dict[int, list[str]], dict[int, str]]:
    keywords: dict[int, list[str]] = {}
    names: dict[int, str] = {}

    for cid in sorted(set(int(x) for x in labels)):
        mask = labels == cid
        mean_weights = np.asarray(tfidf_matrix[mask].mean(axis=0)).ravel()
        top_indices = mean_weights.argsort()[::-1]

        selected: list[str] = []
        for idx in top_indices:
            term = str(feature_names[idx]).strip()
            if not term or any(term in existing or existing in term for existing in selected):
                continue
            selected.append(term)
            if len(selected) >= top_k:
                break

        keywords[cid] = selected
        headline_terms = [w.title() for w in selected[:3]]
        names[cid] = " / ".join(headline_terms) if headline_terms else f"Cluster {cid}"

    return keywords, names


def cluster_tickets(
    tickets: list[SignalTicket],
    max_clusters: int = 8,
    random_state: int = 42,
) -> ClusteringOutput:
    """Cluster tickets with TF-IDF + SVD and select k maximizing silhouette score."""
    n_samples = len(tickets)
    if n_samples < 3:
        labels = np.zeros(n_samples, dtype=int)
        coords = np.zeros((n_samples, 2), dtype=float)
        return ClusteringOutput(
            labels=labels,
            coords_2d=coords,
            silhouette=0.0,
            cluster_keywords={0: ["general"]},
            cluster_names={0: "General Signals"},
        )

    texts = [t.text for t in tickets]
    vectorizer = _build_vectorizer(n_samples)
    tfidf = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()

    n_features = tfidf.shape[1]
    tfidf_norm = normalize(tfidf)

    # Build 2D coordinates for scatter visualization via TruncatedSVD
    if n_features >= 3 and n_samples >= 4:
        svd = TruncatedSVD(n_components=2, random_state=random_state)
        coords_2d = normalize(svd.fit_transform(tfidf_norm))
    elif n_features >= 2:
        coords_2d = tfidf_norm.toarray()[:, :2]
    else:
        coords_2d = np.column_stack([tfidf_norm.toarray()[:, 0], np.zeros(n_samples)])

    k_max = min(max_clusters, n_samples - 1)
    k_min = min(2, k_max)

    best_k = k_min
    best_score = -1.0
    best_labels = np.zeros(n_samples, dtype=int)

    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        candidate_labels = model.fit_predict(tfidf_norm)
        unique_labels = len(set(candidate_labels))
        if unique_labels < 2 or unique_labels >= n_samples:
            continue
        score = float(silhouette_score(tfidf_norm, candidate_labels, metric="cosine"))
        if score > best_score:
            best_score = score
            best_k = k
            best_labels = candidate_labels

    if best_score < 0:
        model = KMeans(n_clusters=k_min, n_init=10, random_state=random_state)
        best_labels = model.fit_predict(tfidf_norm)
        best_score = 0.0

    keywords, names = _extract_cluster_keywords(tfidf, feature_names, best_labels)
    return ClusteringOutput(
        labels=best_labels,
        coords_2d=coords_2d,
        silhouette=round(max(0.0, best_score), 4),
        cluster_keywords=keywords,
        cluster_names=names,
    )
