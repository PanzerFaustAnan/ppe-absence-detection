"""
ppe_study.py - shared code for the PPE absence study.

One file, imported by every notebook, so data preparation and evaluation are identical
everywhere. On Kaggle it is attached as a dataset: https://www.kaggle.com/datasets/ahmedanan17/ppe-study-code
"""
from __future__ import annotations

import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# ---------------------------------------------------------------- class definitions
CPPE_IDS = {"person": 5, "helmet": 0, "no_helmet": 6}          # Construction-PPE source ids
SH17_IDS = {"person": 0, "helmet": 10, "head": 12}             # SH17 source ids (from sh17.yaml)

# The two formulations differ in exactly one thing: whether the model is taught what a
# head WITHOUT a helmet looks like.
FORMULATIONS = {
    "direct": {0: "person", 1: "helmet", 2: "no_helmet"},
    "compositional": {0: "person", 1: "helmet"},
}

HELMET_ON_HEAD_IOA = 0.3     # frozen in notebook 01 (81% of SH17 helmets sit on a head at >= 0.3)
HASH_MAX_DIST = 12           # perceptual-hash distance that links two images into one scene group


# ---------------------------------------------------------------- small geometry helpers
def read_labels(path) -> np.ndarray:
    """(N, 5) array: class, x_center, y_center, width, height (normalized). Empty -> (0, 5)."""
    try:
        a = np.loadtxt(path, ndmin=2)
    except (OSError, ValueError):
        return np.zeros((0, 5))
    return a if a.size else np.zeros((0, 5))


def xywh_to_xyxy(a: np.ndarray) -> np.ndarray:
    return np.stack([a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2,
                     a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2], axis=1)


def ioa(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """intersection(a_i, b_j) / area(a_i) for xyxy boxes -> (len(a), len(b))."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    return inter / np.maximum(area[:, None], 1e-12)


# ---------------------------------------------------------------- source datasets
def list_cppe(root: Path) -> pd.DataFrame:
    rows = []
    for p in sorted((root / "images").glob("*/*")):
        if p.suffix.lower() in IMG_EXT:
            rows.append({"dataset": "Construction-PPE", "source split": p.parent.name, "image": p.name,
                         "path": str(p), "label path": str(root / "labels" / p.parent.name / (p.stem + ".txt"))})
    return pd.DataFrame(rows)


def list_sh17(root: Path) -> pd.DataFrame:
    stem_split = {}
    for split, f in [("train", "train_files.txt"), ("val", "val_files.txt")]:
        for line in (root / f).read_text().split():
            stem_split[Path(line).stem] = split
    rows = []
    for p in sorted((root / "images").iterdir()):
        if p.suffix.lower() in IMG_EXT:
            rows.append({"dataset": "SH17", "source split": stem_split[p.stem], "image": p.name,
                         "path": str(p), "label path": str(root / "labels" / (p.stem + ".txt"))})
    return pd.DataFrame(rows)


def convert_labels(dataset: str, lab: np.ndarray, formulation: str) -> np.ndarray:
    """Map source labels to the shared classes of one formulation."""
    out = []
    if dataset == "Construction-PPE":
        ids = CPPE_IDS
        for row in lab:
            c = int(row[0])
            if c == ids["person"]:
                out.append([0, *row[1:]])
            elif c == ids["helmet"]:
                out.append([1, *row[1:]])
            elif c == ids["no_helmet"] and formulation == "direct":
                out.append([2, *row[1:]])
    else:  # SH17: derive bare heads = heads with no helmet on them
        ids = SH17_IDS
        for row in lab:
            c = int(row[0])
            if c == ids["person"]:
                out.append([0, *row[1:]])
            elif c == ids["helmet"]:
                out.append([1, *row[1:]])
        if formulation == "direct":
            heads = lab[lab[:, 0] == ids["head"]]
            helmets = lab[lab[:, 0] == ids["helmet"]]
            on_head = ioa(xywh_to_xyxy(helmets[:, 1:]), xywh_to_xyxy(heads[:, 1:])).max(axis=0) \
                if len(heads) and len(helmets) else np.zeros(len(heads))
            for row, covered in zip(heads, on_head >= HELMET_ON_HEAD_IOA):
                if not covered:
                    out.append([2, *row[1:]])
    return np.array(out).reshape(-1, 5)


# ---------------------------------------------------------------- scene groups + splits
def phash64(path: str) -> int:
    import imagehash
    with Image.open(path) as im:
        im.draft("RGB", (256, 256))
        return int(str(imagehash.phash(im.convert("RGB"))), 16)


def scene_groups(paths: list[str], max_dist: int = HASH_MAX_DIST, workers: int = 8) -> np.ndarray:
    """Union-find over perceptual-hash neighbours. Returns one group id per image."""
    with ThreadPoolExecutor(workers) as ex:
        hashes = np.array(list(ex.map(phash64, paths)), dtype=np.uint64)
    hb = hashes.view(np.uint8).reshape(-1, 8)
    parent = np.arange(len(paths))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    for i0 in range(0, len(hb), 512):
        d = np.unpackbits(np.bitwise_xor(hb[i0:i0 + 512, None, :], hb[None, :, :]), axis=2).sum(axis=2)
        for i, j in zip(*np.nonzero(d <= max_dist)):
            i += i0
            if i < j:
                parent[find(i)] = find(j)
    return np.array([find(i) for i in range(len(paths))])


def make_splits(df: pd.DataFrame, val_fraction: float = 0.15, seed: int = 0) -> pd.DataFrame:
    """
    test  = the dataset's official validation split (untouched, comparable with other work)
    train/val = official train split, divided BY SCENE GROUP (no group in both)
    Train images whose scene group also appears in test are dropped (conservative).
    """
    df = df.copy()
    test_groups = set(df.loc[df["source split"] == "val", "scene group"])
    df["split"] = np.where(df["source split"] == "val", "test", "train")
    leak = (df["split"] == "train") & df["scene group"].isin(test_groups)
    df.loc[leak, "split"] = "dropped (scene in test)"

    train_groups = sorted(set(df.loc[df["split"] == "train", "scene group"]))
    random.Random(seed).shuffle(train_groups)
    n_train_imgs = (df["split"] == "train").sum()
    sizes = df[df["split"] == "train"].groupby("scene group").size()
    val_groups, count = set(), 0
    for g in train_groups:
        if count >= val_fraction * n_train_imgs:
            break
        val_groups.add(g); count += sizes[g]
    df.loc[(df["split"] == "train") & df["scene group"].isin(val_groups), "split"] = "val"
    return df


# ---------------------------------------------------------------- build YOLO datasets
def build_yolo_dataset(df: pd.DataFrame, formulation: str, out_dir: Path) -> Path:
    """
    Writes a YOLO dataset for one (dataset, formulation):
      images/<split>/<name>  -> symlink to the original image (no copying, read-only input is fine)
      labels/<split>/<stem>.txt -> converted labels
      data.yaml
    """
    out_dir = Path(out_dir)
    for _, r in df[df["split"].isin(["train", "val", "test"])].iterrows():
        img_dst = out_dir / "images" / r["split"] / r["image"]
        lab_dst = out_dir / "labels" / r["split"] / (Path(r["image"]).stem + ".txt")
        img_dst.parent.mkdir(parents=True, exist_ok=True); lab_dst.parent.mkdir(parents=True, exist_ok=True)
        if not img_dst.exists():
            os.symlink(r["path"], img_dst)
        lab = convert_labels(r["dataset"], read_labels(r["label path"]), formulation)
        np.savetxt(lab_dst, lab, fmt=["%d", "%.6f", "%.6f", "%.6f", "%.6f"])
    names = FORMULATIONS[formulation]
    yaml = (f"path: {out_dir}\ntrain: images/train\nval: images/val\ntest: images/test\n"
            "names:\n" + "".join(f"  {k}: {v}\n" for k, v in names.items()))
    (out_dir / "data.yaml").write_text(yaml)
    return out_dir / "data.yaml"


def label_counts(yolo_dir: Path, names: dict) -> pd.DataFrame:
    rows = []
    for split in ["train", "val", "test"]:
        n_img = 0
        for lp in (Path(yolo_dir) / "labels" / split).glob("*.txt"):
            n_img += 1
            for row in read_labels(lp):
                rows.append({"split": split, "class name": names[int(row[0])]})
        rows.append({"split": split, "class name": "(images)", "n": n_img})
    df = pd.DataFrame(rows)
    imgs = df[df["class name"] == "(images)"].set_index("split")["n"]
    t = pd.crosstab(df[df["class name"] != "(images)"]["class name"], df[df["class name"] != "(images)"]["split"])
    t.loc["(images)"] = imgs
    return t[["train", "val", "test"]]


# ================================================================ worker-level evaluation
# Ground truth workers (from SOURCE labels) and the alarm rules of the two formulations.

def gt_workers(dataset: str, lab: np.ndarray):
    """Returns (person boxes xyxy, list of status) for one image. Status in
    {'compliant', 'violation', 'unknown', 'ambiguous'} (same rule as notebook 01)."""
    if dataset == "Construction-PPE":
        ids = CPPE_IDS
        persons = xywh_to_xyxy(lab[lab[:, 0] == ids["person"]][:, 1:])
        pos = xywh_to_xyxy(lab[lab[:, 0] == ids["helmet"]][:, 1:])
        neg = xywh_to_xyxy(lab[lab[:, 0] == ids["no_helmet"]][:, 1:])
    else:
        ids = SH17_IDS
        persons = xywh_to_xyxy(lab[lab[:, 0] == ids["person"]][:, 1:])
        heads = xywh_to_xyxy(lab[lab[:, 0] == ids["head"]][:, 1:])
        helmets = xywh_to_xyxy(lab[lab[:, 0] == ids["helmet"]][:, 1:])
        on = ioa(helmets, heads).max(axis=0) >= HELMET_ON_HEAD_IOA if len(heads) and len(helmets) \
            else np.zeros(len(heads), bool)
        pos, neg = heads[on], heads[~on]
    p_in = centres_inside(pos, persons).any(axis=0) if len(pos) else np.zeros(len(persons), bool)
    n_in = centres_inside(neg, persons).any(axis=0) if len(neg) else np.zeros(len(persons), bool)
    status = [{(True, False): "compliant", (False, True): "violation",
               (False, False): "unknown", (True, True): "ambiguous"}[(bool(a), bool(b))]
              for a, b in zip(p_in, n_in)]
    return persons, status


def centres_inside(inner: np.ndarray, outer: np.ndarray) -> np.ndarray:
    """(len(inner), len(outer)): centre of inner box i lies inside outer box j."""
    if len(inner) == 0 or len(outer) == 0:
        return np.zeros((len(inner), len(outer)), bool)
    cx, cy = (inner[:, 0] + inner[:, 2]) / 2, (inner[:, 1] + inner[:, 3]) / 2
    return (cx[:, None] >= outer[None, :, 0]) & (cx[:, None] <= outer[None, :, 2]) & \
           (cy[:, None] >= outer[None, :, 1]) & (cy[:, None] <= outer[None, :, 3])


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-12)


def predict_to_table(model, image_paths, imgsz=640, batch=16, device=0) -> pd.DataFrame:
    """Run the model once at a very low confidence and keep every box, so thresholds can be
    chosen afterwards without re-running the model. Coordinates normalized (0-1)."""
    # Images are decoded in parallel threads with Ultralytics' own reader (identical pixels to passing
    # paths), because decoding large photos one by one was the bottleneck (SH17: ~260 ms per image).
    from ultralytics.utils.patches import imread
    rows = []
    decode_pool, prefetch = ThreadPoolExecutor(8), ThreadPoolExecutor(1)
    load = lambda c: list(decode_pool.map(imread, c))
    chunks = [image_paths[i:i + batch] for i in range(0, len(image_paths), batch)]
    pending = prefetch.submit(load, chunks[0]) if chunks else None
    for k, chunk in enumerate(chunks):
        imgs = pending.result()
        if k + 1 < len(chunks):                       # decode the next chunk while the model runs on this one
            pending = prefetch.submit(load, chunks[k + 1])
        for path, r in zip(chunk, model.predict(imgs, imgsz=imgsz, conf=0.01, device=device,
                                                verbose=False, batch=len(chunk))):
            b = r.boxes
            for c, s, box in zip(b.cls.tolist(), b.conf.tolist(), b.xyxyn.tolist()):
                rows.append({"image": Path(path).name, "class": int(c), "conf": s,
                             "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]})
    decode_pool.shutdown(); prefetch.shutdown()
    return pd.DataFrame(rows, columns=["image", "class", "conf", "x1", "y1", "x2", "y2"])


PERSON_CONF = 0.25          # fixed for both formulations (not tuned), so only the alarm rule differs
MATCH_IOU = 0.5
HEAD_REGION = 1 / 3         # compositional rule: a helmet must be in the top third of the person box


def image_counts(persons_gt, status_gt, preds: pd.DataFrame, formulation: str, tau: float) -> dict:
    """Worker-level counts for one image at alarm threshold tau."""
    P = preds[(preds["class"] == 0) & (preds.conf >= PERSON_CONF)].sort_values("conf", ascending=False)
    pp = P[["x1", "y1", "x2", "y2"]].to_numpy()
    # alarm per predicted person
    if formulation == "direct":
        nh = preds[(preds["class"] == 2) & (preds.conf >= tau)][["x1", "y1", "x2", "y2"]].to_numpy()
        alarm = centres_inside(nh, pp).any(axis=0) if len(nh) else np.zeros(len(pp), bool)
    else:
        hel = preds[(preds["class"] == 1) & (preds.conf >= tau)][["x1", "y1", "x2", "y2"]].to_numpy()
        head = pp.copy(); head[:, 3] = pp[:, 1] + (pp[:, 3] - pp[:, 1]) * HEAD_REGION
        alarm = ~(centres_inside(hel, head).any(axis=0)) if len(hel) else np.ones(len(pp), bool)
    # greedy matching predicted persons -> ground-truth persons
    m = iou(pp, persons_gt)
    gt_alarm = np.zeros(len(persons_gt), bool); gt_matched = np.zeros(len(persons_gt), bool)
    unmatched_alarms = 0
    for i in range(len(pp)):
        j = int(np.argmax(np.where(gt_matched, -1, m[i]))) if len(persons_gt) else -1
        if j >= 0 and m[i, j] >= MATCH_IOU and not gt_matched[j]:
            gt_matched[j] = True; gt_alarm[j] = alarm[i]
        elif alarm[i]:
            unmatched_alarms += 1
    s = np.array(status_gt)
    return {"tp": int(((s == "violation") & gt_alarm).sum()), "fn": int(((s == "violation") & ~gt_alarm).sum()),
            "fp": int(((s == "compliant") & gt_alarm).sum()), "tn": int(((s == "compliant") & ~gt_alarm).sum()),
            "unknown alarms": int(((s == "unknown") & gt_alarm).sum()), "unknown workers": int((s == "unknown").sum()),
            "alarms on no worker": unmatched_alarms}


def worker_counts(gt: dict, preds: pd.DataFrame, formulation: str, tau: float) -> pd.DataFrame:
    """gt: {image: (persons, status)} -> one row of counts per image."""
    by_img = dict(tuple(preds.groupby("image")))
    empty = preds.iloc[:0]
    return pd.DataFrame([{"image": im, **image_counts(p, s, by_img.get(im, empty), formulation, tau)}
                         for im, (p, s) in gt.items()])


def summarize(c: pd.DataFrame, n_runs: int = 1) -> dict:
    """n_runs: number of runs whose counts were added together per image (per-image counts are divided by it)."""
    tp, fp, fn = c.tp.sum(), c.fp.sum(), c.fn.sum()
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return {"violation precision": prec, "violation recall": rec,
            "violation F1": 2 * prec * rec / max(prec + rec, 1e-12),
            "false-alarm rate on unknown workers": c["unknown alarms"].sum() / max(c["unknown workers"].sum(), 1),
            "alarms on no worker per image": c["alarms on no worker"].sum() / max(len(c) * n_runs, 1)}


GRID_PREREGISTERED = np.round(np.arange(0.05, 0.96, 0.05), 2)
GRID_FINE = np.round(np.r_[np.arange(0.01, 0.05, 0.01), np.arange(0.05, 0.96, 0.05)], 2)   # sensitivity check


def choose_tau(gt, preds, formulation, grid=GRID_PREREGISTERED) -> tuple[float, pd.DataFrame]:
    """Pick the alarm threshold that maximizes violation F1 (use on VAL only)."""
    rows = [{"tau": t, **summarize(worker_counts(gt, preds, formulation, t))} for t in grid]
    sweep = pd.DataFrame(rows)
    return float(sweep.loc[sweep["violation F1"].idxmax(), "tau"]), sweep


def bootstrap_diff(counts_a: pd.DataFrame, counts_b: pd.DataFrame, metric="violation F1",
                   n=1000, seed=0, n_runs: int = 1) -> dict:
    """Paired bootstrap over images: CI of metric(a) - metric(b). Both tables: same images, same order."""
    rng = np.random.default_rng(seed)
    a = counts_a.set_index("image"); b = counts_b.set_index("image").loc[a.index]
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(a), len(a))
        diffs.append(summarize(a.iloc[idx], n_runs)[metric] - summarize(b.iloc[idx], n_runs)[metric])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"difference": summarize(a, n_runs)[metric] - summarize(b, n_runs)[metric], "CI low": lo, "CI high": hi}


def bootstrap_ci(counts: pd.DataFrame, metric="violation F1", n=1000, seed=0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = [summarize(counts.iloc[rng.integers(0, len(counts), len(counts))])[metric] for _ in range(n)]
    return tuple(np.percentile(vals, [2.5, 97.5]))


def pool_runs(count_tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Add per-image counts of several runs (same images). Use summarize(..., n_runs=len(tables))."""
    return pd.concat(count_tables).groupby("image", sort=False).sum(numeric_only=True).reset_index()


def bootstrap_drop_diff(in_a, cross_a, in_b, cross_b, metric="violation recall", n=1000, seed=0,
                        n_runs_a=1, n_runs_b=1) -> dict:
    """
    Transfer drop = metric(in-domain test) - metric(cross-dataset test), per formulation.
    Returns CI of drop(a) - drop(b). The two test sets are resampled independently; within a test set,
    a and b use the same resampled images (paired).
    """
    rng = np.random.default_rng(seed)
    ia, ib = in_a.set_index("image"), in_b.set_index("image").loc[in_a.set_index("image").index]
    ca, cb = cross_a.set_index("image"), cross_b.set_index("image").loc[cross_a.set_index("image").index]

    def drop(i, c, k):
        return summarize(i, k)[metric] - summarize(c, k)[metric]

    point = drop(ia, ca, n_runs_a) - drop(ib, cb, n_runs_b)
    diffs = []
    for _ in range(n):
        x = rng.integers(0, len(ia), len(ia)); y = rng.integers(0, len(ca), len(ca))
        diffs.append(drop(ia.iloc[x], ca.iloc[y], n_runs_a) - drop(ib.iloc[x], cb.iloc[y], n_runs_b))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"drop(a) - drop(b)": point, "CI low": lo, "CI high": hi}


# ================================================================ stress tests (H4)
import subprocess, tempfile

STRESS_LEVELS = {
    "compression": [28, 35, 42, 48],          # H.264 CRF (higher = stronger compression)
    "distance": [0.75, 0.50, 0.35, 0.25],      # scene scale inside a same-size frame
    "motion blur": [2, 4, 8, 16],              # horizontal blur length in px AT THE MODEL'S 640 px INPUT
    "low light": [0.50, 0.30, 0.15, 0.08],     # brightness factor (+ sensor noise)
}


def h264_roundtrip(img: np.ndarray, crf: int) -> np.ndarray:
    """Encode one frame with H.264 (libx264) and decode it again: real video-compression artefacts."""
    import cv2
    h, w = img.shape[:2]
    with tempfile.TemporaryDirectory() as d:
        src, dst = f"{d}/in.png", f"{d}/out.mp4"
        cv2.imwrite(src, img)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
                        "-frames:v", "1", dst], check=True)
        cap = cv2.VideoCapture(dst); ok, out = cap.read(); cap.release()
    assert ok, "could not decode H.264 frame"
    return out[:h, :w]


def corrupt(img: np.ndarray, kind: str, level, seed: int = 0) -> np.ndarray:
    import cv2
    h, w = img.shape[:2]
    if kind == "compression":
        return h264_roundtrip(img, int(level))
    if kind == "distance":
        s = float(level)
        small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        canvas = np.full_like(img, 114)
        y0, x0 = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
        canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
        return canvas
    if kind == "motion blur":
        k = max(1, int(round(level * max(h, w) / 640)))          # convert from 640-px units to image pixels
        kernel = np.ones((1, k), np.float32) / k
        return cv2.filter2D(img, -1, kernel)
    if kind == "low light":
        rng = np.random.default_rng(seed)
        dark = img.astype(np.float32) * float(level)
        noise = rng.normal(0, 4.0, img.shape)                     # sensor noise after the camera raises gain
        return np.clip(dark + noise, 0, 255).astype(np.uint8)
    raise ValueError(kind)


def distance_labels(lab: np.ndarray, scale: float, img_w: int, img_h: int) -> np.ndarray:
    """Move normalized labels to match corrupt(..., 'distance', scale): shrunk and centred."""
    if len(lab) == 0:
        return lab
    out = lab.copy()
    sw, sh = max(1, int(img_w * scale)) / img_w, max(1, int(img_h * scale)) / img_h
    ox, oy = ((img_w - int(img_w * scale)) // 2) / img_w, ((img_h - int(img_h * scale)) // 2) / img_h
    out[:, 1] = lab[:, 1] * sw + ox; out[:, 2] = lab[:, 2] * sh + oy
    out[:, 3] = lab[:, 3] * sw; out[:, 4] = lab[:, 4] * sh
    return out


def predict_arrays(model, images: list[np.ndarray], names: list[str], imgsz=640, batch=16, device=0) -> pd.DataFrame:
    """Same as predict_to_table, but for images already in memory (BGR arrays)."""
    rows = []
    for i0 in range(0, len(images), batch):
        res = model.predict(images[i0:i0 + batch], imgsz=imgsz, conf=0.01, device=device, verbose=False, batch=batch)
        for name, r in zip(names[i0:i0 + batch], res):
            b = r.boxes
            for c, s, box in zip(b.cls.tolist(), b.conf.tolist(), b.xyxyn.tolist()):
                rows.append({"image": name, "class": int(c), "conf": s, "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]})
    return pd.DataFrame(rows, columns=["image", "class", "conf", "x1", "y1", "x2", "y2"])


def bootstrap_drop_diff_paired(clean_a, hard_a, clean_b, hard_b, metric="violation recall", n=1000, seed=0,
                               n_runs=1) -> dict:
    """drop = metric(clean) - metric(corrupted) on the SAME images; CI of drop(a) - drop(b).
    One resample of images is used for all four tables (fully paired)."""
    rng = np.random.default_rng(seed)
    tabs = [t.set_index("image") for t in (clean_a, hard_a, clean_b, hard_b)]
    idx0 = tabs[0].index
    tabs = [t.loc[idx0] for t in tabs]
    f = lambda ts: (summarize(ts[0], n_runs)[metric] - summarize(ts[1], n_runs)[metric]) - \
                   (summarize(ts[2], n_runs)[metric] - summarize(ts[3], n_runs)[metric])
    point = f(tabs)
    diffs = []
    for _ in range(n):
        x = rng.integers(0, len(idx0), len(idx0))
        diffs.append(f([t.iloc[x] for t in tabs]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"drop(a) - drop(b)": point, "CI low": lo, "CI high": hi}


# ================================================================ speed benchmark
def benchmark_latency(model, images: list[np.ndarray], device, warmup=20, runs=200) -> dict:
    """End-to-end latency of one predict call (preprocess + inference + postprocess), batch 1.
    Warm-up first; synchronize the GPU so the timer measures finished work."""
    import time
    import torch
    sync = (lambda: torch.cuda.synchronize()) if device != "cpu" and torch.cuda.is_available() else (lambda: None)
    for i in range(warmup):
        model.predict(images[i % len(images)], imgsz=640, device=device, verbose=False)
    times, infer = [], []
    for i in range(runs):
        sync(); t0 = time.perf_counter()
        r = model.predict(images[i % len(images)], imgsz=640, device=device, verbose=False)[0]
        sync(); times.append((time.perf_counter() - t0) * 1000)
        infer.append(r.speed["inference"])
    t = np.array(times)
    return {"p50 ms": float(np.percentile(t, 50)), "p95 ms": float(np.percentile(t, 95)),
            "inference-only p50 ms": float(np.median(infer)), "frames per second (p50)": float(1000 / np.percentile(t, 50))}


# ================================================================ video pipeline
def person_alarms(boxes_xyxy, cls, conf, formulation: str, tau: float, person_idx: np.ndarray) -> np.ndarray:
    """Per-frame alarm for each person box (same rule as the image evaluation)."""
    persons = boxes_xyxy[person_idx]
    if formulation == "direct":
        nh = boxes_xyxy[(cls == 2) & (conf >= tau)]
        return centres_inside(nh, persons).any(axis=0) if len(nh) else np.zeros(len(persons), bool)
    hel = boxes_xyxy[(cls == 1) & (conf >= tau)]
    head = persons.copy(); head[:, 3] = persons[:, 1] + (persons[:, 3] - persons[:, 1]) * HEAD_REGION
    return ~centres_inside(hel, head).any(axis=0) if len(hel) else np.ones(len(persons), bool)


def run_video(weights, formulation: str, tau: float, video_in, video_out, persist_frames: int = 15,
              device=0, max_frames=None, frame_transform=None, on_second=None) -> dict:
    """
    Video loop: decode -> detect + track (ByteTrack) -> per-person alarm -> persistence filter -> draw -> encode.
    A worker's ALARM switches on only after `persist_frames` consecutive alarm frames, and off only after
    `persist_frames` consecutive clear frames. This removes single-frame flicker.
    Returns timing per stage, events, and how much flicker the filter removed.

    Optional hooks (used for live monitoring in notebook 07):
      frame_transform(frame, frame_index) -> frame   e.g. degrade the image from some point on
      on_second(stats: dict)                         called once per second of video with live statistics
    """
    import time
    import cv2
    from ultralytics import YOLO
    model = YOLO(str(weights))
    if not Path(video_in).exists():
        raise FileNotFoundError(f"Video not found: {video_in}")
    cap = cv2.VideoCapture(str(video_in))
    if not cap.isOpened() or not cap.read()[0]:
        raise RuntimeError(f"OpenCV cannot open or decode this video: {video_in}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)       # rewind after the test read
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    raw_path = str(Path(video_out).with_suffix(".raw.mp4"))
    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    state, run_on, run_off = {}, {}, {}          # per track id: alarm state and streak counters
    raw_prev, raw_switches, filt_switches = {}, 0, 0
    events, stage = [], {"decode": [], "detect + track": [], "alarm logic + draw": [], "encode": []}
    f = 0
    window = {"frames": 0, "person frames": 0, "raw alarms": 0, "ms": 0.0}   # per-second statistics
    while True:
        t0 = time.perf_counter(); ok, frame = cap.read(); t1 = time.perf_counter()
        if not ok or (max_frames and f >= max_frames):
            break
        if frame_transform is not None:
            frame = frame_transform(frame, f)
        r = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=min(tau, 0.1), imgsz=640,
                        device=device, verbose=False)[0]
        t2 = time.perf_counter()
        b = r.boxes
        xyxy, cls, conf = b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()
        ids = b.id.cpu().numpy().astype(int) if b.id is not None else -np.ones(len(cls), int)
        pidx = np.where((cls == 0) & (conf >= PERSON_CONF) & (ids >= 0))[0]
        raw = person_alarms(xyxy, cls, conf, formulation, tau, pidx)
        for k, i in enumerate(pidx):
            tid, a = int(ids[i]), bool(raw[k])
            if raw_prev.get(tid, False) != a:          # every worker starts as "no alarm", same as the filter
                raw_switches += 1
            raw_prev[tid] = a
            run_on[tid] = run_on.get(tid, 0) + 1 if a else 0
            run_off[tid] = run_off.get(tid, 0) + 1 if not a else 0
            was = state.get(tid, False)
            if not was and run_on[tid] >= persist_frames:
                state[tid] = True; filt_switches += 1
                events.append({"track id": tid, "event": "ALARM ON", "frame": f, "time s": round(f / fps, 2)})
            elif was and run_off[tid] >= persist_frames:
                state[tid] = False; filt_switches += 1
                events.append({"track id": tid, "event": "alarm off", "frame": f, "time s": round(f / fps, 2)})
            x1, y1, x2, y2 = xyxy[i].astype(int)
            colour = (0, 0, 255) if state.get(tid) else ((0, 165, 255) if a else (0, 200, 0))
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, max(2, W // 640))
            label = f"ID {tid}" + (" NO HELMET" if state.get(tid) else "")
            cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, W / 1600, colour, max(1, W // 900))
        cv2.putText(frame, f"{formulation} | frame {f}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, W / 1600, (255, 255, 255), max(1, W // 900))
        t3 = time.perf_counter(); writer.write(frame); t4 = time.perf_counter()
        for k, (a, z) in zip(stage, [(t0, t1), (t1, t2), (t2, t3), (t3, t4)]):
            stage[k].append((z - a) * 1000)
        window["frames"] += 1; window["person frames"] += len(pidx); window["raw alarms"] += int(raw.sum())
        window["ms"] += (t4 - t0) * 1000
        if on_second is not None and window["frames"] >= round(fps):
            visible = {int(ids[i]) for i in pidx}
            on_second({"second": int(round(f / fps)), "frame": f,
                       "workers in view": window["person frames"] / window["frames"],
                       "raw alarm rate": window["raw alarms"] / max(window["person frames"], 1),
                       "confirmed alarms": sum(1 for t in visible if state.get(t)),
                       "pipeline fps": 1000 * window["frames"] / max(window["ms"], 1e-9)})
            window = {"frames": 0, "person frames": 0, "raw alarms": 0, "ms": 0.0}
        f += 1
    cap.release(); writer.release()
    import shutil
    if shutil.which("ffmpeg"):       # re-encode to H.264 so browsers can play it
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw_path, "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                        str(video_out)], check=True)
        Path(raw_path).unlink(missing_ok=True)
    else:                            # no ffmpeg (e.g. plain Windows): keep OpenCV's mp4v file (plays in VLC / Media Player)
        Path(raw_path).replace(video_out)
    minutes = f / fps / 60
    timing = {k: {"median ms": float(np.median(v)), "p95 ms": float(np.percentile(v, 95))} for k, v in stage.items()}
    total = float(np.median(np.sum([stage[k] for k in stage], axis=0)))
    return {"frames": f, "video fps": fps, "resolution": f"{W}x{H}", "timing": timing,
            "pipeline frames per second (median)": 1000 / total,
            "alarm switches per minute, raw per-frame": raw_switches / max(minutes, 1e-9),
            "alarm switches per minute, with persistence filter": filt_switches / max(minutes, 1e-9),
            "events": events}


# ================================================================ MLflow model (notebook 07)
try:
    import mlflow.pyfunc as _mlflow_pyfunc
    _PyfuncBase = _mlflow_pyfunc.PythonModel
except ImportError:                     # mlflow is optional for everything else in this module
    _PyfuncBase = object


class PPEAlarmModel(_PyfuncBase):
    """
    MLflow pyfunc model = YOLO weights + the alarm rule + its threshold, packaged as one deployable unit.
    Input:  DataFrame with a column "image_path".
    Output: one row per detected worker: image, box (normalized), person confidence, alarm (True = no helmet).
    """

    def __init__(self, formulation: str, tau: float):
        self.formulation, self.tau = formulation, float(tau)

    def load_context(self, context):
        from ultralytics import YOLO
        self.model = YOLO(context.artifacts["weights"])

    def predict(self, context, model_input, params=None):
        rows = []
        for path in model_input["image_path"].tolist():
            r = self.model.predict(path, imgsz=640, conf=0.01, verbose=False)[0]
            b = r.boxes
            xyxy, cls, conf = b.xyxyn.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()
            pidx = np.where((cls == 0) & (conf >= PERSON_CONF))[0]
            alarms = person_alarms(xyxy, cls, conf, self.formulation, self.tau, pidx)
            for k, i in enumerate(pidx):
                rows.append({"image": Path(path).name, "x1": float(xyxy[i, 0]), "y1": float(xyxy[i, 1]),
                             "x2": float(xyxy[i, 2]), "y2": float(xyxy[i, 3]),
                             "person confidence": float(conf[i]), "alarm": bool(alarms[k])})
        return pd.DataFrame(rows, columns=["image", "x1", "y1", "x2", "y2", "person confidence", "alarm"])
