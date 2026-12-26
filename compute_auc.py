"""SPARK 帧级 ROC-AUC。用法：python compute_auc_modes_final.py --mode original|A|B

依赖：numpy、scikit-learn。默认运行 original。
标注 temporal_label 支持 [10, 20, 30, 40] 或 [[10, 20], [30, 40]]，
均采用左闭右开区间，起点 -1 的占位区间会跳过。

默认目录（可由命令行覆盖）：
  original: Data/vision_features/   和 Data/segment_level_score/
  A、B:     Data/A/vision_features/ 和 Data/A/segment_level_score/（B 同理）

A/B 需要上游按同一组窗口导出特征和分数。可直接导入 iter_windows：
    from compute_auc_modes_final import iter_windows
    for start, end in iter_windows(num_frames, "A"):
        clip = frames[start:end]    # 在上游对这个窗口重新提取特征、评分

每个视频保存一个 [窗口数, 特征维度] 的 .npy，行按窗口起点升序排列。
对应 JSON 用零起始帧号作键，end 不含在区间内。例：视频共 48 帧，模式 A
    {"0": {"end": 32, "score": 0.2}, "16": {"end": 48, "score": 0.9}}
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import auc, roc_curve


# (窗口长度, 步长, 片段中心高斯带宽)，单位均为帧。A/B 是实验配置。
PRESETS = {"A": (32, 16, 8.0), "B": (16, 8, 4.0)}


def iter_windows(num_frames, mode):
    """供上游提取特征使用。末窗截断，覆盖最后一帧后停止。"""
    length, stride, _ = PRESETS[mode.upper()]
    for start in range(0, num_frames, stride):
        end = min(start + length, num_frames)
        yield start, end
        if end == num_frames:
            break


def refine_scores(features, scores, original):
    """保留全视频相似度检索、15 段高斯平滑及一位小数取整。"""
    if features.ndim != 2 or len(features) != len(scores) or not len(scores):
        raise ValueError(f"特征形状 {features.shape} 与分数数量 {len(scores)} 不匹配")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any() or not np.isfinite(scores).all():
        raise ValueError("存在零向量、NaN 或无穷大，请检查输入")
    v = features / norms
    similarity = v @ v.T
    k = int(0.15 * len(scores))
    # 当 k=0 时，-0: 会选取全部窗口。
    indices = np.argsort(similarity, axis=1)[:, -k:]
    refined = []
    for row, ids in zip(similarity, indices):
        logits = row[ids] * 10
        weights = np.exp(logits - np.max(logits))
        refined.append(np.dot(weights / weights.sum(), scores[ids]))

    size, sigma = 15, 10.0
    # Python 整除行为：-15//2 为 -8，右端为 7。
    x = np.linspace(-size // 2, size // 2, size)
    kernel = np.exp(-x**2 / (2 * sigma**2))
    kernel /= kernel.sum()
    if original:
        smoothed = np.convolve(refined, kernel, mode="same")[:len(scores)]
    else:
        # 当视频少于 15 段时也使输出与输入逐段对齐。
        offset = size // 2
        smoothed = np.convolve(refined, kernel, mode="full")[offset:offset + len(scores)]
    return np.array([round(value, 1) for value in smoothed])


def overlap_decode(windows, scores, n, sigma_p):
    """式 (29)–(31)：在覆盖同一帧的所有窗口之间归一化。"""
    numerator = np.zeros(n)
    denominator = np.zeros(n)
    for (start, end), score in zip(windows, scores):
        center = (start + end - 1) / 2.0
        t = np.arange(start, end)
        weight = np.exp(-0.5 * ((t - center) / sigma_p)**2)
        numerator[start:end] += weight * score
        denominator[start:end] += weight
    if np.any(denominator <= 0):
        raise ValueError("存在未覆盖的帧或权重下溢，请检查窗口和 sigma_p")
    return numerator / denominator


def predict(features, records, n, mode="original", sigma_p=None, video_weight=None):
    if not records or n < 1:
        raise ValueError("视频长度或分数记录为空")
    original = mode == "original"
    keys = list(records)  # 严格保留 JSON 插入顺序
    if not original:
        length, stride, default_sigma = PRESETS[mode]
        sigma_p = default_sigma if sigma_p is None else sigma_p
        if not (np.isfinite(sigma_p) and sigma_p > 0):
            raise ValueError("sigma_p 必须为有限正数")
        keys.sort(key=int)
        windows = [(int(s), int(records[s]["end"])) for s in keys]
        expected = list(iter_windows(n, mode))
        # 同时接受按 range(0, n, stride) 枚举的全部尾窗。
        full = [(s, min(s + length, n)) for s in range(0, n, stride)]
        if windows != expected and windows != full:
            raise ValueError(
                f"模式 {mode} 要求长度 {length}、步长 {stride} 的 [start, end) 窗口。"
                f"实际前两个区间 {windows[:2]}，参考区间 {expected[:2]}。"
                "请用对应窗口重新导出特征与分数。"
            )

    scores = np.asarray([records[s]["score"] for s in keys], dtype=float)
    if scores.ndim != 1:
        raise ValueError("每个窗口必须对应一个标量 score")
    values = refine_scores(features, scores, original)
    if original:
        counts = np.full(len(keys), 16, dtype=int)
        counts[-1] = int(records[keys[-1]]["end"]) - int(keys[-1])
        if counts[-1] < 0 or counts.sum() != n:
            raise ValueError(f"原版展开长度 {counts.sum()} 与标注长度 {n} 不一致")
        pred = np.repeat(values, counts)
    else:
        pred = overlap_decode(windows, values, n, sigma_p)

    # 视频级位置权重独立于式 (30) 的片段中心权重，默认仅原版开启。
    if video_weight is None:
        video_weight = original
    if video_weight and n > 1:
        center = n // 2
        pred *= np.exp(-0.5 * ((np.arange(n) - center) / center)**2)
    return pred


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["original", "A", "B"], default="original")
    parser.add_argument("--ann", type=Path, default=Path("Data/UCF_Eval.json"))
    parser.add_argument("--vision-folder", type=Path)
    parser.add_argument("--score-folder", type=Path)
    parser.add_argument("--sigma-p", type=float, help="只用于 A/B，默认分别为 8/4 帧")
    parser.add_argument("--video-weight", choices=["on", "off"],
                        help="全视频中心加权，默认 original 开，A/B 关")
    args = parser.parse_args()
    if args.mode == "original" and args.sigma_p is not None:
        parser.error("--sigma-p 仅适用于 A/B")
    root = Path("Data") if args.mode == "original" else Path("Data") / args.mode
    vision = args.vision_folder or root / "vision_features"
    folder = args.score_folder or root / "segment_level_score"
    video_weight = args.mode == "original" if args.video_weight is None else args.video_weight == "on"
    for path in (vision, folder):
        if not path.is_dir():
            parser.error(f"缺少 {path}，请准备对应模式的输入，或指定 --vision-folder 和 --score-folder")
    all_pred, all_gt = [], []
    for sample in json.loads(args.ann.read_text(encoding="utf-8")):
        key = sample["video"].split("/")[-1].split(".")[0]
        n = int(sample["length"])
        try:
            records = json.loads((folder / (key + ".json")).read_text(encoding="utf-8"))
            features = np.load(vision / (key + ".npy"), allow_pickle=False)
            pred = predict(features, records, n, args.mode, args.sigma_p, video_weight)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{key}: {exc}") from exc
        gt = np.zeros(n, dtype=np.uint8)
        labels = sample["temporal_label"]
        if labels and isinstance(labels[0], list):
            intervals = labels
        else:
            if len(labels) % 2:
                raise ValueError(f"{key}: temporal_label 必须含成对的起止帧")
            intervals = zip(labels[::2], labels[1::2])
        for start, end in intervals:
            if start != -1:
                gt[start:min(end, n)] = 1
        all_pred.append(pred)
        all_gt.append(gt)
    if not all_gt or np.unique(np.concatenate(all_gt)).size < 2:
        parser.error("ROC-AUC 至少需要一个正常帧和一个异常帧")
    fpr, tpr, _ = roc_curve(np.concatenate(all_gt), np.concatenate(all_pred))
    print(f"mode={args.mode}, video_weight={video_weight}, ROC-AUC={auc(fpr, tpr):.8f}")


if __name__ == "__main__":
    main()
