# Cluster-aware Event-space Inference for SPARK-VAD

This add-on implements the event clustering and cluster-level posterior inference described in the revised SPARK method.

## Why this design

The final event space may contain several paraphrases of the same underlying event, for example:

- `a car suddenly swerves`
- `a vehicle makes an abrupt lane deviation`
- `the car sharply changes lanes`

Treating these descriptions as independent hypotheses can (i) duplicate posterior evidence and (ii) let paraphrases occupy multiple positions in the limited Top-M hypothesis set.

The implementation therefore distinguishes **textual prototypes** from **semantic event hypotheses**:

1. **Offline clustering:** cluster normal and abnormal prototypes separately in the frozen VLM text-embedding space.
2. **Keep all prototypes:** do not discard paraphrases after clustering.
3. **Segment-adaptive cluster evidence:** at test time compute segment--prototype compatibility for all prototypes and use the maximum compatibility inside each cluster as the score of that semantic event hypothesis.
4. **Cluster-level Top-M posterior:** select Top-M clusters, normalize only these cluster scores, and sum posterior mass assigned to abnormal clusters.

The key implementation order is:

```text
raw prototype compatibility
        -> intra-cluster max
        -> Top-M semantic clusters
        -> softmax / restricted posterior
        -> sum posterior of abnormal clusters
```

Do **not** perform prototype-level softmax first and merge clusters afterwards, because duplicate paraphrases would already have changed the softmax denominator.

---

## Files

- `event_clustering.py`: polarity-preserving complete-link clustering and JSON serialization.
- `cluster_inference.py`: cluster-level Top-M posterior inference.

No additional clustering library is required.

---

## 1. Build clusters after the final event-selection stage

After the final planning round and abnormal-event filtering, keep the same final event lists used by the original test script:

```python
normal_events = normal_traffic_conditions
abnormal_events = abnormal_traffic_conditions
```

Encode all events with the **same frozen VLM text encoder used by SPARK**. Suppose the resulting L2-normalized embeddings are:

```python
normal_text_features   # [N_normal, D]
abnormal_text_features # [N_abnormal, D]
```

Then build the cluster index:

```python
from event_clustering import build_event_cluster_index

cluster_index = build_event_cluster_index(
    normal_events=normal_events,
    abnormal_events=abnormal_events,
    normal_embeddings=normal_text_features,
    abnormal_embeddings=abnormal_text_features,
    similarity_threshold=0.90,
)

print(cluster_index.summary())
cluster_index.save_json("event_clusters.json")
```

Normal and abnormal events are clustered **separately** so that clustering never erases event polarity.

`similarity_threshold=0.90` is only a starting value. For reported experiments, set the threshold before final test-set evaluation. A useful diagnostic is to inspect cluster purity and the compression ratio at several thresholds rather than selecting the threshold on test AUC.

---

## 2. Cluster-aware inference

Use the original event order:

```python
all_events = normal_events + abnormal_events
all_text_features = torch.cat(
    [normal_text_features, abnormal_text_features], dim=0
)
```

Compute segment--prototype compatibility exactly as in the original SPARK implementation. For cosine similarity:

```python
import torch.nn.functional as F

segment_features = F.normalize(segment_features.float(), dim=-1)
all_text_features = F.normalize(all_text_features.float(), dim=-1)
prototype_scores = segment_features @ all_text_features.T
# shape: [num_segments, num_prototypes]
```

If the original `test.py` applies a fixed logit scale before softmax, keep that same scale. The only change is that the scores must remain **pre-softmax** until after cluster aggregation.

Then run cluster-level posterior inference:

```python
from cluster_inference import ClusterPosteriorInferencer

inferencer = ClusterPosteriorInferencer(
    cluster_index=cluster_index,
    top_m=20,
    temperature=1.0,  # keep consistent with the original scoring scale
)

result = inferencer(prototype_scores)
segment_anomaly_scores = result.anomaly_score
```

`segment_anomaly_scores` has one anomaly posterior per segment. The original temporal smoothing and frame-level decoding can remain unchanged.

---

## 3. Event-level explanation

For a selected segment:

```python
evidence = inferencer.explain_one(result, row=0)
for item in evidence[:3]:
    print(item)
```

Each selected cluster contributes only once to the posterior, while the reported `best_prototype` is selected adaptively for the current segment from all textual realizations in that cluster.
