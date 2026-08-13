"""Cluster-aware posterior inference for SPARK-VAD.

Important ordering rule
-----------------------
The input to this module must be *pre-softmax* segment--prototype compatibility
scores (e.g. cosine similarities, or exactly the same scaled logits used by the
original SPARK test script).  Do not first normalize over all textual
prototypes and then merge clusters: duplicate paraphrases would already have
changed the softmax denominator.

Correct order:
    prototype compatibility -> intra-cluster max -> Top-M clusters
    -> cluster-level restricted posterior -> abnormal posterior mass
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F

from event_clustering import EventCluster, EventClusterIndex


@dataclass
class ClusterInferenceOutput:
    anomaly_score: torch.Tensor
    cluster_scores: torch.Tensor
    top_cluster_ids: torch.Tensor
    top_cluster_scores: torch.Tensor
    top_cluster_posterior: torch.Tensor
    top_cluster_polarity: torch.Tensor
    best_prototype_indices: torch.Tensor


class ClusterPosteriorInferencer:
    """Convert prototype-level compatibility into cluster-level posterior mass."""

    def __init__(
        self,
        cluster_index: EventClusterIndex,
        top_m: int = 20,
        temperature: float = 1.0,
    ) -> None:
        if top_m <= 0:
            raise ValueError("top_m must be positive")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if not cluster_index.clusters:
            raise ValueError("cluster_index contains no clusters")

        self.cluster_index = cluster_index
        self.top_m = int(top_m)
        self.temperature = float(temperature)
        self._members = [list(c.members) for c in cluster_index.clusters]
        self._cluster_polarity = torch.tensor(
            [c.polarity for c in cluster_index.clusters], dtype=torch.long
        )

    def _aggregate_clusters(
        self, prototype_scores: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Max-pool all textual realizations belonging to one semantic event.

        Args:
            prototype_scores: [..., P] raw segment--prototype compatibility.

        Returns:
            cluster_scores: [..., C].
            best_prototype_indices: [..., C] global prototype ids chosen
                adaptively for each segment and cluster.
        """

        if prototype_scores.shape[-1] != len(self.cluster_index.events):
            raise ValueError(
                "prototype_scores last dimension does not match number of events: "
                f"{prototype_scores.shape[-1]} vs {len(self.cluster_index.events)}"
            )

        device = prototype_scores.device
        cluster_scores: List[torch.Tensor] = []
        best_members: List[torch.Tensor] = []

        for members in self._members:
            member_idx = torch.tensor(members, dtype=torch.long, device=device)
            member_scores = prototype_scores.index_select(-1, member_idx)
            values, local_argmax = member_scores.max(dim=-1)
            best_global = member_idx[local_argmax]
            cluster_scores.append(values)
            best_members.append(best_global)

        return torch.stack(cluster_scores, dim=-1), torch.stack(best_members, dim=-1)

    @torch.no_grad()
    def __call__(self, prototype_scores: torch.Tensor) -> ClusterInferenceOutput:
        """Perform Top-M restricted posterior inference over semantic clusters.

        ``prototype_scores`` may have shape [P], [B, P], or any [..., P].
        The output preserves all leading dimensions.
        """

        cluster_scores, best_proto = self._aggregate_clusters(prototype_scores)
        num_clusters = cluster_scores.shape[-1]
        k = min(self.top_m, num_clusters)

        top_scores, top_cluster_ids = torch.topk(
            cluster_scores, k=k, dim=-1, largest=True, sorted=True
        )

        # Posterior is formed only after semantic duplicates have been collapsed
        # to one score per event cluster.
        top_posterior = F.softmax(top_scores / self.temperature, dim=-1)

        cluster_polarity = self._cluster_polarity.to(prototype_scores.device)
        top_polarity = cluster_polarity[top_cluster_ids]
        anomaly_score = (top_posterior * top_polarity.to(top_posterior.dtype)).sum(dim=-1)

        top_best_proto = torch.gather(best_proto, dim=-1, index=top_cluster_ids)

        return ClusterInferenceOutput(
            anomaly_score=anomaly_score,
            cluster_scores=cluster_scores,
            top_cluster_ids=top_cluster_ids,
            top_cluster_scores=top_scores,
            top_cluster_posterior=top_posterior,
            top_cluster_polarity=top_polarity,
            best_prototype_indices=top_best_proto,
        )

    def explain_one(self, output: ClusterInferenceOutput, row: int = 0) -> List[Dict]:
        """Return human-readable event evidence for one segment in a batch."""

        # Convert a [P]-input output to a batch-like view.
        ids = output.top_cluster_ids
        scores = output.top_cluster_scores
        posterior = output.top_cluster_posterior
        polarity = output.top_cluster_polarity
        best_proto = output.best_prototype_indices

        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
            scores = scores.unsqueeze(0)
            posterior = posterior.unsqueeze(0)
            polarity = polarity.unsqueeze(0)
            best_proto = best_proto.unsqueeze(0)

        result = []
        for rank in range(ids.shape[-1]):
            cid = int(ids[row, rank].item())
            pid = int(best_proto[row, rank].item())
            cluster = self.cluster_index.clusters[cid]
            result.append(
                {
                    "rank": rank + 1,
                    "cluster_id": cid,
                    "polarity": "abnormal" if int(polarity[row, rank]) else "normal",
                    "cluster_score": float(scores[row, rank].item()),
                    "posterior": float(posterior[row, rank].item()),
                    "best_prototype_index": pid,
                    "best_prototype": self.cluster_index.events[pid],
                    "cluster_size": len(cluster.members),
                    "cluster_members": [self.cluster_index.events[m] for m in cluster.members],
                }
            )
        return result
