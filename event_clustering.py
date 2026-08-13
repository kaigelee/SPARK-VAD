"""Polarity-preserving event clustering for SPARK-VAD.

This module is intentionally independent of the ImageBind implementation.  It
expects text embeddings that have already been extracted by the same frozen VLM
used by SPARK for segment--event matching.

Design:
    1. Cluster normal and abnormal event prototypes separately.
    2. Use cosine similarity in the frozen VLM text space.
    3. Use complete-link threshold clustering to avoid transitive chaining.
    4. Keep every textual prototype.  Clustering only defines which prototypes
       correspond to the same latent semantic event hypothesis.

At inference time, do NOT replace a cluster with its representative prototype.
Use ``cluster_inference.py`` to match a segment against all prototypes and then
aggregate prototype evidence into one score per cluster.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class EventCluster:
    """One polarity-preserving semantic event cluster.

    Attributes:
        cluster_id: Global cluster id in the combined event space.
        polarity: 0 for normal, 1 for abnormal.
        members: Global prototype indices.  The global prototype order is
            ``normal_events + abnormal_events``.
        representative: Global index of the medoid prototype.  This is used
            only for visualization / logging, not as the sole inference input.
    """

    cluster_id: int
    polarity: int
    members: List[int]
    representative: int


@dataclass
class EventClusterIndex:
    """Serializable cluster metadata for the final SPARK event space."""

    events: List[str]
    prototype_polarity: List[int]
    clusters: List[EventCluster]
    similarity_threshold: float
    linkage: str = "complete"

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "events": self.events,
            "prototype_polarity": self.prototype_polarity,
            "similarity_threshold": self.similarity_threshold,
            "linkage": self.linkage,
            "clusters": [asdict(c) for c in self.clusters],
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "EventClusterIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        payload["clusters"] = [EventCluster(**x) for x in payload["clusters"]]
        return cls(**payload)

    def summary(self) -> Dict[str, float]:
        sizes = [len(c.members) for c in self.clusters]
        n_proto = len(self.events)
        n_cluster = len(self.clusters)
        return {
            "num_prototypes": n_proto,
            "num_clusters": n_cluster,
            "compression_ratio": n_cluster / max(n_proto, 1),
            "mean_cluster_size": sum(sizes) / max(n_cluster, 1),
            "max_cluster_size": max(sizes, default=0),
            "singleton_fraction": sum(s == 1 for s in sizes) / max(n_cluster, 1),
        }


def _normalize_embeddings(embeddings: torch.Tensor) -> torch.Tensor:
    if embeddings.ndim != 2:
        raise ValueError(f"Expected [N, D] embeddings, got {tuple(embeddings.shape)}")
    return F.normalize(embeddings.float(), p=2, dim=-1)


def _complete_link_threshold_clustering(
    embeddings: torch.Tensor,
    similarity_threshold: float,
) -> List[List[int]]:
    """Deterministic complete-link clustering with a cosine threshold.

    Two clusters are mergeable only when *every* cross-cluster prototype pair
    has cosine similarity >= ``similarity_threshold``.  This is intentionally
    stricter than graph connected-components / single-link clustering and
    prevents semantic chaining such as A~B and B~C from forcing A and C into
    the same event cluster when A and C are not sufficiently similar.

    The event spaces in SPARK are small, so the simple O(N^3)-style routine is
    preferable to introducing an additional clustering dependency.
    """

    if not -1.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be in [-1, 1]")

    emb = _normalize_embeddings(embeddings).cpu()
    n = emb.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    sim = emb @ emb.T
    clusters: List[List[int]] = [[i] for i in range(n)]

    while True:
        best_pair = None
        best_complete_link = float("-inf")

        for a in range(len(clusters)):
            idx_a = torch.tensor(clusters[a], dtype=torch.long)
            for b in range(a + 1, len(clusters)):
                idx_b = torch.tensor(clusters[b], dtype=torch.long)
                # Complete-link similarity = weakest cross-cluster pair.
                cross = sim.index_select(0, idx_a).index_select(1, idx_b)
                score = float(cross.min().item())
                if score < similarity_threshold:
                    continue

                # Deterministic tie-breaking: first highest-scoring pair in
                # lexicographic cluster order.
                if score > best_complete_link:
                    best_complete_link = score
                    best_pair = (a, b)

        if best_pair is None:
            break

        a, b = best_pair
        merged = sorted(clusters[a] + clusters[b])
        clusters[a] = merged
        del clusters[b]

    clusters.sort(key=lambda x: x[0])
    return clusters


def _medoid_index(local_members: Sequence[int], sim: torch.Tensor) -> int:
    """Return the local member with the largest mean intra-cluster similarity."""

    if len(local_members) == 1:
        return int(local_members[0])
    idx = torch.tensor(local_members, dtype=torch.long)
    intra = sim.index_select(0, idx).index_select(1, idx)
    mean_sim = intra.mean(dim=1)
    return int(local_members[int(mean_sim.argmax().item())])


def _cluster_one_polarity(
    embeddings: torch.Tensor,
    polarity: int,
    global_offset: int,
    cluster_id_offset: int,
    similarity_threshold: float,
) -> List[EventCluster]:
    emb = _normalize_embeddings(embeddings).cpu()
    sim = emb @ emb.T if emb.numel() else torch.empty((0, 0))
    local_clusters = _complete_link_threshold_clustering(emb, similarity_threshold)

    out: List[EventCluster] = []
    for local_cluster_id, members in enumerate(local_clusters):
        medoid_local = _medoid_index(members, sim)
        out.append(
            EventCluster(
                cluster_id=cluster_id_offset + local_cluster_id,
                polarity=polarity,
                members=[global_offset + i for i in members],
                representative=global_offset + medoid_local,
            )
        )
    return out


def build_event_cluster_index(
    normal_events: Sequence[str],
    abnormal_events: Sequence[str],
    normal_embeddings: torch.Tensor,
    abnormal_embeddings: torch.Tensor,
    similarity_threshold: float = 0.90,
) -> EventClusterIndex:
    """Cluster the final SPARK event space separately within each polarity.

    Args:
        normal_events: Final retained normal event descriptions.
        abnormal_events: Final retained abnormal event descriptions.
        normal_embeddings: [N_normal, D] text embeddings from the frozen VLM.
        abnormal_embeddings: [N_abnormal, D] text embeddings from the same VLM.
        similarity_threshold: Cosine-similarity threshold for complete-link
            clustering.  Select this *before* final test-set evaluation.

    Returns:
        EventClusterIndex whose global prototype order is
        ``normal_events + abnormal_events``.
    """

    normal_events = list(normal_events)
    abnormal_events = list(abnormal_events)

    if len(normal_events) != int(normal_embeddings.shape[0]):
        raise ValueError("normal_events and normal_embeddings have different lengths")
    if len(abnormal_events) != int(abnormal_embeddings.shape[0]):
        raise ValueError("abnormal_events and abnormal_embeddings have different lengths")

    normal_clusters = _cluster_one_polarity(
        normal_embeddings,
        polarity=0,
        global_offset=0,
        cluster_id_offset=0,
        similarity_threshold=similarity_threshold,
    )
    abnormal_clusters = _cluster_one_polarity(
        abnormal_embeddings,
        polarity=1,
        global_offset=len(normal_events),
        cluster_id_offset=len(normal_clusters),
        similarity_threshold=similarity_threshold,
    )

    return EventClusterIndex(
        events=normal_events + abnormal_events,
        prototype_polarity=[0] * len(normal_events) + [1] * len(abnormal_events),
        clusters=normal_clusters + abnormal_clusters,
        similarity_threshold=float(similarity_threshold),
    )
