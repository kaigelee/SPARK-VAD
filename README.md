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

## 9. Testing: `Traffic-VAD/test.py`

### Purpose

`Traffic-VAD/test.py` evaluates the selected event set on the test set and reports AUC.

### Main Variables

```python
# Dataset name
dataset = "TAD"

# Feature folder
feature_dir = "video_feature"

# Test video frame path and annotation files
root_path = f"/root/autodl-tmp/{dataset}/frames_test"
annotationfile_path = f"/root/autodl-tmp/{dataset}/test.txt"
ann_root = f'/root/autodl-tmp/{dataset}/test.json'

# Event set to be tested
normal_traffic_conditions = ...
abnormal_traffic_conditions = ...
```

The variables `normal_traffic_conditions` and `abnormal_traffic_conditions` should be filled with the selected event set from `sort_and_filter.py`.

### Run

```bash
cd Traffic-VAD
python test.py
```

The script will output the AUC on the test set.

---

## 10. Recommended Usage Workflow

A typical epoch-level workflow is:

```bash
python training.py
```

Then manually copy the generated normal and abnormal events into `train_after.py`:

```bash
python train_after.py
```

Then copy the printed event-score dictionaries into `sort_and_filter.py`:

```bash
python sort_and_filter.py
```

Then manually select the top-10 normal and abnormal events, update `update_instruction.py`, and run:

```bash
python update_instruction.py
```

Finally, copy the generated keywords into `VERA_optimizer_instruct_2.txt` and start the next epoch.

After obtaining the final event set, evaluate it on the test set:

```bash
cd Traffic-VAD
python test.py
```

---

## 11. Notes

- The current implementation contains several manual steps.
- The output event file name in `training.py` should be manually updated for each epoch, such as `ep1`, `ep2`, and `ep3`.
- The generated event sets should be manually copied into `train_after.py`.
- The printed scoring dictionaries from `train_after.py` should be manually copied into `sort_and_filter.py`.
- The selected high-quality events should be manually copied into `update_instruction.py`.
- The generated keywords from `update_instruction.py` should be manually copied into `VERA_optimizer_instruct_2.txt` for the next epoch.
- Before running the code, replace `/root/autodl-tmp/VAD` with your own local path.


## TODO List

- [ ] Replace hard-coded paths with configurable arguments or a unified configuration file.
- [ ] Add command-line arguments for dataset name, model path, feature directory, annotation files, and output paths.
- [ ] Automate epoch-level file naming and output management, such as `ep1`, `ep2`, and `ep3`.
- [ ] Reduce manual copy-and-paste operations by automatically passing generated events, scoring results, selected events, and updated keywords between scripts.
- [ ] Save intermediate outputs, including generated events, event scores, filtered event sets, and keywords, in structured files such as `.json`.
- [ ] Integrate `training.py`, `train_after.py`, `sort_and_filter.py`, and `update_instruction.py` into a unified epoch-level pipeline.
