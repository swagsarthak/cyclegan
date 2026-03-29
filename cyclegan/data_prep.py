from __future__ import annotations

import hashlib
import shutil
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from .utils import ensure_dir, save_json


TIMEOFDAY_MAP = {
    "daytime": "day",
    "day": "day",
    "night": "night",
    "dawn/dusk": "ambiguous",
    "dawn": "ambiguous",
    "dusk": "ambiguous",
}


def _iter_image_paths(raw_root: Path, splits: list[str], extensions: set[str]) -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []
    for split in splits:
        split_root = raw_root / split
        if not split_root.exists():
            continue
        for path in sorted(split_root.rglob("*")):
            if path.is_file() and path.suffix.lower() in extensions:
                items.append((split, path))
    return items


def _sha1(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _load_timeofday_labels(labels_path: Path | None) -> dict[str, str]:
    if labels_path is None or not labels_path.exists():
        return {}

    with labels_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, dict):
        records = payload.get("frames") or payload.get("images") or payload.get("labels") or []
    elif isinstance(payload, list):
        records = payload
    else:
        records = []

    mapping: dict[str, str] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        name = record.get("name") or record.get("file_name") or record.get("filename")
        attributes = record.get("attributes") or {}
        timeofday = attributes.get("timeofday") or record.get("timeofday")
        if name and timeofday:
            mapping[Path(name).name] = str(timeofday).strip().lower()
    return mapping


def _compute_image_record(split: str, path: Path, config: dict[str, Any]) -> dict[str, Any]:
    data_config = config["data"]
    classification_config = data_config["classification"]

    record: dict[str, Any] = {
        "split": split,
        "path": str(path),
        "filename": path.name,
        "stem": path.stem,
        "status": "ok",
        "reason": "",
    }

    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
            width, height = image.size
            record["width"] = width
            record["height"] = height

            if width < data_config["min_width"] or height < data_config["min_height"]:
                record["status"] = "filtered"
                record["reason"] = "too_small"

            resized = image.resize(
                (
                    classification_config["resize_width"],
                    classification_config["resize_height"],
                ),
                Image.Resampling.BICUBIC,
            )
            array = np.asarray(resized, dtype=np.float32) / 255.0
            gray = array.mean(axis=2)
            max_channel = array.max(axis=2)
            min_channel = array.min(axis=2)
            saturation = np.divide(
                max_channel - min_channel,
                np.maximum(max_channel, 1e-6),
            )
            gray_u8 = (gray * 255.0).astype(np.uint8)

            record.update(
                {
                    "sha1": _sha1(path),
                    "mean_luma": float(gray.mean()),
                    "std_luma": float(gray.std()),
                    "dark_fraction": float((gray < classification_config["dark_threshold"]).mean()),
                    "bright_fraction": float((gray > classification_config["bright_threshold"]).mean()),
                    "saturation_mean": float(saturation.mean()),
                    "saturation_std": float(saturation.std()),
                    "laplacian_var": float(cv2.Laplacian(gray_u8, cv2.CV_32F).var()),
                }
            )
    except (OSError, UnidentifiedImageError) as exc:
        record["status"] = "error"
        record["reason"] = f"decode_error:{exc.__class__.__name__}"
        record["sha1"] = ""

    return record


def _assign_domains_with_kmeans(
    frame: pd.DataFrame,
    config: dict[str, Any],
    unlabeled_mask: pd.Series,
) -> pd.DataFrame:
    classification_config = config["data"]["classification"]
    feature_columns = [
        "mean_luma",
        "std_luma",
        "dark_fraction",
        "bright_fraction",
        "saturation_mean",
        "saturation_std",
    ]

    candidates = frame.loc[unlabeled_mask, feature_columns]
    if candidates.empty:
        return frame

    if len(candidates) < 3:
        thresholds = frame.loc[unlabeled_mask, "mean_luma"]
        frame.loc[unlabeled_mask & (frame["mean_luma"] <= thresholds.median()), "domain"] = "night"
        frame.loc[unlabeled_mask & (frame["mean_luma"] > thresholds.median()), "domain"] = "day"
        frame.loc[unlabeled_mask, "domain_method"] = "median_fallback"
        frame.loc[unlabeled_mask, "domain_confidence"] = 1.0
        return frame

    scaler = StandardScaler()
    features = scaler.fit_transform(candidates.to_numpy())
    method = classification_config.get("method", "kmeans2_margin")
    random_state = classification_config["random_state"]

    if method == "kmeans3":
        kmeans = KMeans(n_clusters=3, n_init=10, random_state=random_state)
        labels = kmeans.fit_predict(features)
        distances = kmeans.transform(features)
        ordered_clusters = (
            pd.DataFrame(
                {
                    "cluster": labels,
                    "mean_luma": frame.loc[unlabeled_mask, "mean_luma"].to_numpy(),
                }
            )
            .groupby("cluster")["mean_luma"]
            .mean()
            .sort_values()
            .index.tolist()
        )

        cluster_to_domain = {
            ordered_clusters[0]: "night",
            ordered_clusters[1]: "ambiguous",
            ordered_clusters[2]: "day",
        }
        confidence = []
        for row in distances:
            sorted_row = np.sort(row)
            confidence.append(float((sorted_row[1] - sorted_row[0]) / max(sorted_row[1], 1e-6)))

        frame.loc[unlabeled_mask, "cluster"] = labels
        frame.loc[unlabeled_mask, "domain"] = [cluster_to_domain[label] for label in labels]
        frame.loc[unlabeled_mask, "domain_method"] = "kmeans3"
        frame.loc[unlabeled_mask, "domain_confidence"] = confidence
        return frame

    kmeans = KMeans(n_clusters=2, n_init=10, random_state=random_state)
    labels = kmeans.fit_predict(features)
    distances = kmeans.transform(features)
    ordered_clusters = (
        pd.DataFrame(
            {
                "cluster": labels,
                "mean_luma": frame.loc[unlabeled_mask, "mean_luma"].to_numpy(),
            }
        )
        .groupby("cluster")["mean_luma"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    cluster_to_domain = {
        ordered_clusters[0]: "night",
        ordered_clusters[1]: "day",
    }
    sorted_distances = np.sort(distances, axis=1)
    confidence = (sorted_distances[:, 1] - sorted_distances[:, 0]) / np.maximum(sorted_distances[:, 1], 1e-6)
    ambiguous_margin = float(classification_config.get("ambiguous_margin", 0.08))
    assigned_domains = np.array([cluster_to_domain[label] for label in labels], dtype=object)
    assigned_domains[confidence < ambiguous_margin] = "ambiguous"

    frame.loc[unlabeled_mask, "cluster"] = labels
    frame.loc[unlabeled_mask, "domain"] = assigned_domains
    frame.loc[unlabeled_mask, "domain_method"] = "kmeans2_margin"
    frame.loc[unlabeled_mask, "domain_confidence"] = confidence
    return frame


def _assign_domains(frame: pd.DataFrame, config: dict[str, Any], label_map: dict[str, str]) -> pd.DataFrame:
    frame["domain"] = "unassigned"
    frame["domain_method"] = "unassigned"
    frame["domain_confidence"] = 0.0
    frame["label_timeofday"] = frame["filename"].map(label_map).fillna("")

    valid_mask = (frame["status"] == "ok") & (~frame["duplicate_within_split"])
    labeled_mask = valid_mask & frame["label_timeofday"].isin(TIMEOFDAY_MAP.keys())

    if config["data"]["use_label_timeofday_if_available"] and labeled_mask.any():
        frame.loc[labeled_mask, "domain"] = frame.loc[labeled_mask, "label_timeofday"].map(TIMEOFDAY_MAP)
        frame.loc[labeled_mask, "domain_method"] = "label"
        frame.loc[labeled_mask, "domain_confidence"] = 1.0

    unlabeled_mask = valid_mask & (frame["domain"] == "unassigned")
    frame = _assign_domains_with_kmeans(frame, config, unlabeled_mask)

    frame.loc[frame["domain"] == "unassigned", "domain"] = "ambiguous"
    return frame


def prepare_dataset(config: dict[str, Any]) -> dict[str, Any]:
    raw_root = Path(config["data"]["raw_root"])
    processed_root = ensure_dir(config["data"]["processed_root"])
    reports_root = ensure_dir(config["output"]["reports_dir"])
    label_path = Path(config["data"]["labels_json"]) if config["data"]["labels_json"] else None
    extensions = {ext.lower() for ext in config["data"]["file_extensions"]}

    # Refresh the managed prepared dataset tree so reruns do not mix old domain assignments
    for split in config["data"]["splits"]:
        split_root = processed_root / split
        if split_root.exists():
            shutil.rmtree(split_root)

    items = _iter_image_paths(raw_root, config["data"]["splits"], extensions)
    if not items:
        raise FileNotFoundError(f"No image files found under {raw_root}")

    records = []
    for split, path in tqdm(items, desc="Scanning images"):
        records.append(_compute_image_record(split, path, config))

    frame = pd.DataFrame.from_records(records)
    frame["duplicate_within_split"] = frame.duplicated(subset=["split", "sha1"], keep="first")
    cross_split_duplicates = frame[frame["sha1"].ne("") & frame.duplicated(subset=["sha1"], keep=False)].copy()

    label_map = _load_timeofday_labels(label_path)
    frame = _assign_domains(frame, config, label_map)

    keep_ambiguous = config["data"]["classification"]["keep_ambiguous"]
    frame["copied"] = False
    copy_mask = (frame["status"] == "ok") & (~frame["duplicate_within_split"])
    if not keep_ambiguous:
        copy_mask &= frame["domain"].isin(["night", "day"])

    for row in tqdm(frame.loc[copy_mask].itertuples(index=False), total=int(copy_mask.sum()), desc="Copying cleaned images"):
        destination = processed_root / row.split / row.domain / row.filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(row.path, destination)
        frame.loc[frame["path"] == row.path, "copied"] = True

    manifest_path = reports_root / "dataset_manifest.csv"
    frame.to_csv(manifest_path, index=False)

    if not cross_split_duplicates.empty:
        cross_split_duplicates.to_csv(reports_root / "cross_split_duplicates.csv", index=False)

    copied = frame[frame["copied"]]
    summary = {
        "raw_root": str(raw_root),
        "processed_root": str(processed_root),
        "num_images_scanned": int(len(frame)),
        "num_valid_images": int((frame["status"] == "ok").sum()),
        "num_duplicate_within_split": int(frame["duplicate_within_split"].sum()),
        "num_cross_split_duplicate_rows": int(len(cross_split_duplicates)),
        "labels_used": bool(label_map),
        "label_coverage": int((frame["domain_method"] == "label").sum()),
        "copied_count": int(len(copied)),
        "counts_by_split_domain": {
            f"{split}/{domain}": int(count)
            for (split, domain), count in copied.groupby(["split", "domain"]).size().items()
        },
        "manifest_path": str(manifest_path),
    }
    save_json(summary, reports_root / "prepare_summary.json")
    return summary
