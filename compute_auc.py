"""SPARK TAD 帧级 ROC-AUC。仅改变分数传播，不改变视觉观察窗口或初始评分。

用法（依赖 numpy、scikit-learn）：
  python compute_auc.py                  # 原版
  python compute_auc.py --mode A         # 32 帧，sigma_p=8
  python compute_auc.py --mode B         # 48 帧，sigma_p=12
  python compute_auc.py --mode all       # 同一批输入，一次比较三种模式
  python compute_auc.py --mode A --sigma-p 6

三种模式使用同一份 TAD 数据。请从原版脚本的工作目录运行，相对路径为：
  标注：../shared-nvme/shared-nvme/test.json
  特征：../shared-nvme/TAD/TAD_test_vision_feature/
  分数：./TAD_after_InterVL2-8B_test/
保留标注中的完整文件名，如 clip.mp4 对应 clip.mp4.json 和 clip.mp4.npy。
JSON 插入顺序须与特征矩阵的行顺序一致。每个 score
对应 16 帧，尾段按 end - 最后一个键计算，end 不含在区间内。temporal_label
可用 [10, 20, 30, 40] 或 [[10, 20], [30, 40]]，跳过起点为 -1 的占位区间。

A/B 默认以原版输出区间的中点为锚点。例：帧 0..15 对应 7.5，帧 16..31
对应 23.5。若 JSON 键本身就是评分的中心帧号，可显式选 --anchor key。
传播范围在视频边界截断，截断后不移动锚点。所有模式默认保留视频中心加权。
"""
import argparse
from pathlib import Path
import json

import numpy as np
from sklearn.metrics import auc, roc_curve


STEP = 16  # 原始分数的输出间隔
PRESETS = {"A": (32, 8.0), "B": (48, 12.0)}  # 传播宽度、片段中心高斯带宽（帧）
MODES = ("original", "A", "B")


def refine_scores(features, scores):
    """所有模式共用原版的全视频相似度检索、15 段高斯平滑及一位小数取整。"""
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
    x = np.linspace(-size // 2, size // 2, size)
    kernel = np.exp(-x**2 / (2 * sigma**2))
    kernel /= kernel.sum()
    # 所有模式使用完全相同的短视频截取逻辑。
    smoothed = np.convolve(refined, kernel, mode="same")[:len(scores)]
    return np.array([round(value, 1) for value in smoothed])


def prepare_scores(features, records, n):
    """只执行一次特征相似性检索与平滑，保持 JSON 原有顺序。"""
    if not records or n < 1:
        raise ValueError("视频长度或分数记录为空")
    keys = list(records)
    counts = np.full(len(keys), STEP, dtype=int)
    counts[-1] = int(records[keys[-1]]["end"]) - int(keys[-1])
    if counts[-1] < 0 or counts.sum() != n:
        raise ValueError(f"原版展开长度 {counts.sum()} 与标注长度 {n} 不一致，请检查末段 end")
    scores = np.asarray([records[s]["score"] for s in keys], dtype=float)
    if scores.ndim != 1:
        raise ValueError("每个窗口必须对应一个标量 score")
    return refine_scores(features, scores), counts, keys


def propagation_centers(counts, keys, anchor):
    if anchor == "midpoint":
        # 按实际输出帧计算尾段中点。即使只有 1 帧，也有明确的中心。
        return np.cumsum(counts) - (counts + 1) / 2.0
    if anchor == "key":
        centers = np.array([int(k) for k in keys], dtype=float)
        if np.any(np.diff(centers) != STEP) or centers[0] < 0 or centers[-1] >= counts.sum():
            raise ValueError("--anchor key 要求键为视频内按顺序排列、间隔 16 帧的中心帧号")
        return centers
    raise ValueError(f"未知锚点类型：{anchor}")


def overlap_decode(centers, scores, n, width, sigma_p):
    """在传播区间内按距离加权并逐帧归一化，参照式 (29)–(31)。"""
    if not np.isfinite(sigma_p) or sigma_p <= 0:
        raise ValueError("sigma_p 必须为有限正数")
    numerator = np.zeros(n)
    denominator = np.zeros(n)
    # 区间为 [center - width/2, center + width/2)，仅截断越界部分。
    lefts = np.ceil(centers - width / 2).astype(int)
    for left, center, score in zip(lefts, centers, scores):
        start, end = max(0, left), min(n, left + width)
        t = np.arange(start, end)
        weight = np.exp(-0.5 * ((t - center) / sigma_p)**2)
        numerator[start:end] += weight * score
        denominator[start:end] += weight
    if np.any(denominator <= 0):
        raise ValueError("部分帧未覆盖或权重下溢，请检查评分锚点、尾段或 sigma_p")
    return numerator / denominator


def predict_modes(features, records, n, modes=MODES, sigma_p=None,
                  video_weight=True, anchor="midpoint"):
    """各模式复用相同片段分数。只有帧级传播策略不同。"""
    values, counts, keys = prepare_scores(features, records, n)
    video_kernel = None
    if video_weight and n > 1:
        center = n // 2
        video_kernel = np.exp(-0.5 * ((np.arange(n) - center) / center)**2)

    result = {}
    for mode in modes:
        if mode == "original":
            pred = np.repeat(values, counts)
        elif mode in PRESETS:
            width, default_sigma = PRESETS[mode]
            active = counts > 0
            centers = propagation_centers(counts, keys, anchor)
            pred = overlap_decode(centers[active], values[active], n, width,
                                  default_sigma if sigma_p is None else sigma_p)
        else:
            raise ValueError(f"未知模式：{mode}")
        if video_kernel is not None:
            pred *= video_kernel
        result[mode] = pred
    return result


def predict(features, records, n, mode="original", sigma_p=None,
            video_weight=None, anchor="midpoint"):
    """单模式调用，兼容旧版 predict 的参数顺序，返回长度为 n 的帧分数。"""
    return predict_modes(features, records, n, (mode,), sigma_p,
                         True if video_weight is None else video_weight, anchor)[mode]


def build_gt(labels, n):
    gt = np.zeros(n, dtype=np.uint8)
    if labels and isinstance(labels[0], list):
        intervals = labels
    else:
        if len(labels) % 2:
            raise ValueError("temporal_label 必须含成对的起止帧")
        intervals = zip(labels[::2], labels[1::2])
    for start, end in intervals:
        if start != -1:
            gt[start:min(end, n)] = 1
    return gt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=(*MODES, "all"), default="original")
    parser.add_argument("--ann", type=Path, default=Path("../shared-nvme/shared-nvme/test.json"))
    parser.add_argument("--vision-folder", type=Path, default=Path("../shared-nvme/TAD/TAD_test_vision_feature/"))
    parser.add_argument("--score-folder", type=Path, default=Path("./TAD_after_InterVL2-8B_test/"))
    parser.add_argument("--sigma-p", type=float, help="覆盖 A/B 带宽，all 时同时对 A 和 B 生效")
    parser.add_argument("--anchor", choices=["midpoint", "key"], default="midpoint",
                        help="A/B 的时间锚点，默认使用原版输出区间中点")
    parser.add_argument("--video-weight", choices=["on", "off"], default="on",
                        help="是否启用视频中心加权，所有模式默认开启")
    args = parser.parse_args()
    if args.mode == "original" and (args.sigma_p is not None or args.anchor != "midpoint"):
        parser.error("--sigma-p 和 --anchor 仅用于 A、B 或 all")
    if args.sigma_p is not None and not (np.isfinite(args.sigma_p) and args.sigma_p > 0):
        parser.error("--sigma-p 必须为有限正数")
    if not args.ann.is_file():
        parser.error(f"找不到标注文件 {args.ann}")
    for path in (args.vision_folder, args.score_folder):
        if not path.is_dir():
            parser.error(f"缺少目录 {path}，可用 --vision-folder 和 --score-folder 指定")
    modes = MODES if args.mode == "all" else (args.mode,)
    video_weight = args.video_weight == "on"
    all_pred = {mode: [] for mode in modes}
    all_gt = []
    for sample in json.loads(args.ann.read_text(encoding="utf-8")):
        key = sample["video"].split("/")[-1]
        n = int(sample["length"])
        try:
            records = json.loads((args.score_folder / (key + ".json")).read_text(encoding="utf-8"))
            features = np.load(args.vision_folder / (key + ".npy"), allow_pickle=False)
            pred = predict_modes(features, records, n, modes, args.sigma_p, video_weight, args.anchor)
            gt = build_gt(sample["temporal_label"], n)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"{key}: {exc}")
        for mode in modes:
            all_pred[mode].append(pred[mode])
        all_gt.append(gt)
    if not all_gt:
        parser.error("没有可评估的视频")
    gt = np.concatenate(all_gt)
    if not gt.any() or gt.all():
        parser.error("ROC-AUC 至少需要一个正常帧和一个异常帧")
    for mode in modes:
        fpr, tpr, _ = roc_curve(gt, np.concatenate(all_pred.pop(mode)))
        extra = ""
        if mode in PRESETS:
            width, default_sigma = PRESETS[mode]
            sigma = default_sigma if args.sigma_p is None else args.sigma_p
            extra = f"width={width}, sigma_p={sigma:g}, anchor={args.anchor}, "
        print(f"mode={mode}, {extra}video_weight={video_weight}, ROC-AUC={auc(fpr, tpr):.8f}")


if __name__ == "__main__":
    main()
