![](assets/logo.png)


# Video Anomaly Detection Code Usage

This repository provides a multi-stage pipeline for semantic event-space construction and posterior inference for video anomaly detection.

SPARK first uses a Multimodal Large Language Model (MLLM) to generate and iteratively refine normal/abnormal event descriptions from weakly labeled training videos. After semantic planning, semantically redundant event descriptions are grouped into polarity-preserving event clusters. During inference, a frozen Vision-Language Model (VLM) matches each video segment against all retained textual prototypes, aggregates the evidence within each event cluster, and estimates the posterior mass assigned to abnormal event hypotheses.

The current workflow contains several manual steps, including manually updating event files, copying generated event lists, and updating keyword prompts between epochs.


## 1. Environment Setup

Create and activate the Conda environment:

```bash
conda create -n SPARK_VAD python=3.10
conda activate SPARK_VAD
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Install FlashAttention using the provided wheel file:

```bash
pip install flash_attn-2.7.4.post1+cu12torch2.6cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
```

## 2. Data Preparation

You may refer to `transformer_data.py` to generate the training and testing JSON files.

The generated JSON files are used by the training and testing scripts.

---

## 3. Overall Pipeline

SPARK consists of two main stages:

1. **Offline Semantic Planning**
2. **Cluster-aware Semantic Inference**

The overall workflow is:

```text
training.py
    -> generate normal/abnormal event descriptions

train_after.py
    -> evaluate generated event descriptions

sort_and_filter.py
    -> filter and retain reliable events

update_instruction.py
    -> extract and merge semantic keywords
    -> update the prompt for the next planning epoch

    [repeat semantic planning for multiple epochs]

Final event prototypes
    -> event_clustering.py
    -> polarity-preserving semantic event clustering

Traffic-VAD/test.py + cluster_inference.py
    -> segment-prototype matching
    -> intra-cluster evidence aggregation
    -> Top-M event-cluster selection
    -> cluster-level posterior inference
    -> anomaly score and AUC
```
---

## 4. Event Generation: `training.py`


### Purpose

`training.py` generates normal and abnormal event descriptions based on the input video segments and the semantic keywords accumulated from previous planning epochs.

### Main Variables

```python
# Output path of generated events.
# Currently, the file name should be manually changed for each epoch:
# ep1 -> ep2 -> ep3 -> ...
text_file = './TAD_InterVL3/generated_events_InterVL3_TAD_no_keyframe_ep1_test.txt'

# Path to the MLLM weights
path = '/root/autodl-tmp/InternVL3-8B'

# Dataset name
data_set = "TAD"

# Training dataset.
# vis_root: root path of video frames
# ann_root: annotation file
# num_sampled_frame: number of sampled frames for each video
train_dataset = Video_Instruct_Dataset(
    vis_root=f'/root/autodl-tmp/{data_set}/frames_train',
    ann_root=f'/root/autodl-tmp/{data_set}/train_new_.json',
    num_sampled_frame=16,
    vlm_model=vlm_model
)

# Validation dataset.
# This dataset is currently not used in the main workflow.
val_dataset = Video_Instruct_Dataset(
    vis_root=f'/root/autodl-tmp/{data_set}/frames_train',
    ann_root=f'/root/autodl-tmp/{data_set}/val_new_.json',
    TEST_FLAG=True,
    num_sampled_frame=16,
    vlm_model=vlm_model
)

# Prompt file
file = open('VERA_optimizer_instruct_2.txt', 'r')
optimizer_instruct = file.read()
```

The trainer is defined as follows:

```python
trainer = pl.Trainer(
    logger=tb_logger,
    val_check_interval=280,
    log_every_n_steps=5,
    max_epochs=1,
    enable_checkpointing=False,
    devices=1,
    accelerator="gpu",
    # strategy="ddp"
)
```

Here, `val_check_interval=280` is used because the validation dataset is currently not used, and `280` corresponds to the number of training videos.

### Path Modification

Before running the script, globally replace the following path with your local repository path:

```text
/root/autodl-tmp/VAD
```

For example:

```text
/path/to/VAD
```

### Run

```bash
python training.py
```

After running this script, the generated normal and abnormal event descriptions will be saved to the file specified by `text_file`.

---

## 5. Prompt File: `VERA_optimizer_instruct_2.txt`

This file defines the instruction used by `training.py` to generate event descriptions.

```text
You are tasked with generating events in the given video segments based on a series of consecutive image frames and corresponding keywords.
The given video is [$label] events. Please generate [$num] distinct [$label] events based on the input video frames.

The content inside the following brackets is empty for ep1.
For ep_n where n > 1, it should be filled with the keywords generated from the previous epoch ep_n-1.

{
normal_keywords = ["navigating", "road", "passing", "vehicles", "storefronts", "sidewalk", "pedestrians", "intersection", "retail area", "fire truck", "driving", "cars", "green area"]
abnormal_keywords = ["swerves", "swerving", "narrowly misses", "narrowly missing", "pedestrian", "debris", "lost control", "sudden", "vehicle", "highway", "scatters debris", "miss collision site", "avoid", "scatter debris", "miss pedestrian", "miss car", "miss parking area", "miss highway", "miss intersection", "miss pedestrian cross", "miss another vehicle"]
}

Output events in the following format, make sure to generate events that are clear and contextually relevant to the video content:
[$desc_list]
Please strictly follow the format, DO NOT OUTPUT ANYTHING ELSE EXCEPT EVENTS DESCRIPTION.
```

For the first epoch, the keyword section is empty.

For later epochs, copy the keywords generated by `update_instruction.py` into this prompt file.

---

## 6. Event Scoring: `train_after.py`

### Purpose

`train_after.py` evaluates the event descriptions generated during the current semantic planning epoch.

A frozen ImageBind-Huge model is used to measure the compatibility between video segments and textual event descriptions.


### Main Variables

```python
# Dataset name
dataset = "TAD"

# Path to pre-generated video features.
# Each .npy file corresponds to the visual feature of a 1-second video segment.
# The features are extracted using ImageBind-Huge.
feature_dir = "video_feature"

# After running training.py, the generated events are saved in a file such as:
# generated_events_InterVL3_TAD_no_keyframe_ep1_test.txt
# Copy the generated normal and abnormal event sets into the following variables.
normal_traffic_conditions = ...
abnormal_traffic_conditions = ...

# Video frame path and annotation file path
vis_root = f'/root/autodl-tmp/{dataset}/frames_train'
ann_root = f'/root/autodl-tmp/{dataset}/train_new_.json'
```

### Path Modification

Before running the script, globally replace the following path with your local repository path:

```text
/root/autodl-tmp/VAD
```

For example:

```text
/path/to/VAD
```

### Run

```bash
python train_after.py
```

The script will print the score of each normal and abnormal event in dictionary format:

```python
print(dict_tab_norm)
print(dict_tab_abnorm)
```

The printed results are in the following format:

```python
{
    "event_1": score_1,
    "event_2": score_2,
    ...
}
```

---

## 7. Event Filtering: `sort_and_filter.py`

### Purpose

`sort_and_filter.py` filters the scored event descriptions.

The current implementation retains:

```text
all normal events
+
all abnormal events whose score is larger than 0
```

The asymmetric filtering strategy follows the weakly supervised VAD assumption that normal videos contain only normal events, whereas anomalous videos may contain both normal and abnormal segments.

Therefore, abnormal hypotheses contradicted by normal videos can be removed, while normal hypotheses should not be rejected simply because they also appear in anomalous videos.

### Main Variables

After running `train_after.py`, copy the printed dictionaries into:

```python
normal_tab = ...
abnormal_tab = ...
```

### Run

```bash
python sort_and_filter.py
```

The output is the filtered event set of the current planning epoch.

For intermediate epochs, the highest-scoring events are further used for keyword induction.

For the **final planning epoch**, the retained event set is additionally processed by the semantic clustering stage described in Section 9.

---

## 8. Keyword Update: `update_instruction.py`

### Purpose

`update_instruction.py` generates keywords from the selected high-quality events and merges them with the keywords from the previous epoch.

The generated keywords are used to update the keyword section in `VERA_optimizer_instruct_2.txt` for the next epoch.

### Main Variables

After running `sort_and_filter.py`, manually select the top-10 highest-scoring normal events and the top-10 highest-scoring abnormal events from the current epoch.

Then concatenate them with the previous epoch’s `normal_events_good` and `abnormal_events_good`.

For example:

```text
epoch 1: 10 normal events + 10 abnormal events
epoch 2: 20 normal events + 20 abnormal events
...
```

Set the following variables:

```python
normal_events_good = ...
abnormal_events_good = ...

# Path to the model
path = '/root/autodl-tmp/InternVL3-8B'
```

### Run

```bash
python update_instruction.py
```

After running this script, copy the generated keywords into `VERA_optimizer_instruct_2.txt` for the next epoch.

---


## 9. Event-Space Consolidation: `event_clustering.py`

### Purpose

MLLM-generated event prototypes may contain multiple textual descriptions of the same underlying semantic event.

For example:

```text
a car suddenly swerves
a vehicle sharply deviates from its lane
the car makes an abrupt lateral maneuver
```

These descriptions may correspond to the same latent event hypothesis.

If they are treated as independent hypotheses during posterior inference, semantically duplicated descriptions may receive duplicated posterior support and may occupy multiple positions in the limited Top-M hypothesis set.

SPARK therefore performs **polarity-preserving semantic clustering** after the final semantic planning epoch.

### Key Design

Normal and abnormal events are clustered separately:

```text
normal prototypes   -> normal event clusters
abnormal prototypes -> abnormal event clusters
```

This preserves the normal/abnormal provenance of each event hypothesis.

The current implementation uses cosine similarity in the frozen VLM text embedding space and complete-link threshold clustering.

Importantly, **clustering does not discard textual prototypes**.

Each cluster retains all of its member descriptions:

```text
Semantic Event Cluster
    |- textual prototype 1
    |- textual prototype 2
    |- textual prototype 3
    ...
```

The cluster medoid is stored only for visualization or logging. It is **not** used as the sole inference prototype.

### Example

```python
from event_clustering import build_event_cluster_index

cluster_index = build_event_cluster_index(
    normal_events=normal_traffic_conditions,
    abnormal_events=abnormal_traffic_conditions,
    normal_embeddings=normal_text_features,
    abnormal_embeddings=abnormal_text_features,
    similarity_threshold=0.90,
)

print(cluster_index.summary())

cluster_index.save_json("event_clusters.json")
```

Example statistics:

```text
num_prototypes
num_clusters
compression_ratio
mean_cluster_size
max_cluster_size
singleton_fraction
```

The default threshold `0.90` is provided as an initial setting. The threshold should be fixed before final test-set evaluation.

---

## 10. Cluster-Aware Semantic Inference: `cluster_inference.py`

### Purpose

After clustering, SPARK performs posterior inference over **semantic event clusters rather than individual textual descriptions**.

However, all textual prototypes inside each cluster are retained for segment-event matching.

For a video segment \(s_i\), the procedure is:

```text
segment
    -> compatibility with all textual prototypes
    -> maximum compatibility within each semantic cluster
    -> Top-M semantic event clusters
    -> cluster-level restricted posterior
    -> posterior mass assigned to abnormal clusters
```

### Step 1: Prototype-Level Compatibility

Let

```text
prototype_scores[..., p]
```

denote the raw segment-prototype compatibility scores.

These scores must be **pre-softmax compatibility scores**.

### Step 2: Intra-Cluster Evidence Aggregation

For each semantic event cluster, SPARK selects the textual realization that best matches the current video segment:

```python
cluster_score = max(
    prototype_scores[e]
    for e in cluster_members
)
```

Thus, different video segments may select different textual descriptions from the same semantic event cluster.

This preserves the complementary visual-language alignment provided by multiple textual realizations while preventing them from being counted as multiple independent semantic hypotheses.

### Step 3: Top-M Cluster Selection

The Top-M most relevant semantic event clusters are selected according to their cluster-level scores.

### Step 4: Cluster-Level Posterior

Posterior normalization is applied **after** intra-cluster aggregation:

```text
prototype compatibility
    -> intra-cluster max
    -> Top-M clusters
    -> softmax
    -> abnormal posterior mass
```

Do **not** apply softmax over all prototypes before cluster aggregation.

Otherwise, duplicated textual prototypes would already affect the normalization denominator.

### Example

```python
from cluster_inference import ClusterPosteriorInferencer

inferencer = ClusterPosteriorInferencer(
    cluster_index=cluster_index,
    top_m=20,
    temperature=1.0,
)

# prototype_scores contains raw segment-prototype compatibility.
result = inferencer(prototype_scores)

anomaly_scores = result.anomaly_score
```

For qualitative analysis, the most relevant event evidence can also be retrieved:

```python
evidence = inferencer.explain_one(result, row=0)

for item in evidence:
    print(item)
```

Each selected semantic cluster reports:

```text
cluster id
normal / abnormal polarity
cluster score
posterior probability
best-matching textual prototype
all textual prototypes belonging to the cluster
```

---

## 11. Testing

### Prototype-Level Baseline

The original prototype-level inference can be evaluated using:

```bash
cd Traffic-VAD
python test.py
```

where:

```python
normal_traffic_conditions = ...
abnormal_traffic_conditions = ...
```

contain the final event prototypes.

This setting treats individual textual event descriptions as independent hypotheses and can be retained as an ablation baseline.

### Cluster-Aware Inference

For the complete cluster-aware SPARK inference, the test pipeline should:

1. load the final event prototypes;
2. load `event_clusters.json`;
3. compute raw segment-prototype compatibility;
4. apply `ClusterPosteriorInferencer`;
5. use the resulting segment-level anomaly scores for temporal smoothing and frame-level evaluation.

The subsequent temporal smoothing, frame-level score propagation, and AUC computation remain unchanged.

---

## 12. Recommended Usage Workflow

A typical semantic planning epoch is:

```bash
python training.py
```

Copy the generated event descriptions into `train_after.py` and run:

```bash
python train_after.py
```

Copy the event-score dictionaries into `sort_and_filter.py`:

```bash
python sort_and_filter.py
```

For intermediate epochs, select high-quality events and run:

```bash
python update_instruction.py
```

Copy the generated keywords into:

```text
VERA_optimizer_instruct_2.txt
```

and start the next semantic planning epoch.

After completing the final planning epoch:

```text
final filtered normal/abnormal events
        ↓
text embedding extraction
        ↓
event_clustering.py
        ↓
event_clusters.json
        ↓
cluster-aware test inference
        ↓
AUC / AP
```

The semantic planning procedure therefore remains unchanged, while event clustering is introduced only as a final event-space consolidation step before inference.

---

## 13. Notes

- The current implementation still contains several manual copy-and-paste operations.
- The output event file name in `training.py` should currently be manually updated for each epoch.
- Generated event descriptions should currently be manually copied into `train_after.py`.
- Event-score dictionaries should currently be manually copied into `sort_and_filter.py`.
- Selected high-quality events should currently be manually copied into `update_instruction.py`.
- Generated keywords should currently be manually copied into `VERA_optimizer_instruct_2.txt`.
- Event clustering should be performed only after obtaining the final event space.
- Normal and abnormal prototypes are always clustered separately.
- Clustering groups semantically equivalent descriptions but does not remove their textual representations.
- Posterior normalization should be performed at the cluster level, after intra-cluster prototype aggregation.
- The clustering similarity threshold should be fixed before final test-set evaluation.
- Before running the code, replace `/root/autodl-tmp/VAD` with your own local path.

---

## 14. TODO List

- [ ] Replace hard-coded paths with configurable arguments or a unified configuration file.
- [ ] Add command-line arguments for dataset name, model path, feature directory, annotation files, and output paths.
- [ ] Automate epoch-level file naming and output management.
- [ ] Reduce manual copy-and-paste operations between semantic planning stages.
- [ ] Save generated events, event scores, filtered events, keywords, and cluster metadata in structured `.json` files.
- [ ] Integrate `training.py`, `train_after.py`, `sort_and_filter.py`, and `update_instruction.py` into a unified semantic-planning pipeline.
- [ ] Integrate event clustering directly into the final event-space construction pipeline.
- [ ] Integrate `ClusterPosteriorInferencer` into `Traffic-VAD/test.py`.
- [ ] Add configurable clustering threshold, Top-M, and posterior temperature arguments.
- [ ] Report event-space statistics such as the number of prototypes, number of semantic clusters, and cluster-size distribution.
- [ ] Provide prototype-level and cluster-level inference modes for ablation studies..
