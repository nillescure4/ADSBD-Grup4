"""Task 03: deterministic, group-safe train/validation/test splits of the P2 corpus.

Reads only a Task 02 versioned local corpus. Does not read or modify P1,
create semantic image/text pairs, or load embedding models.

Usage: python -m src.p2.dataset_preparation.split_corpus
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import unicodedata
from typing import Any

SCHEMA_VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CORPUS_ROOT = PROJECT_ROOT / "data" / "p2" / "dataset_preparation"
DEFAULT_OUTPUT_ROOT = DEFAULT_CORPUS_ROOT / "splits"
SPLITS = ("train", "validation", "test")
DEFAULT_RATIOS = (0.70, 0.15, 0.15)
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
VERSION_RE = re.compile(r"corpus-v\d+-[0-9a-f]{16}\Z")


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def jsonl(rows: list[dict[str, Any]]) -> bytes:
    return b"".join((json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8") for item in rows)


def sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def load_jsonl(body: bytes, filename: str) -> list[dict[str, Any]]:
    records = []
    for number, line in enumerate(body.decode("utf-8-sig").splitlines(), 1):
        if line.strip():
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{filename}:{number}: expected a JSON object")
            records.append(record)
    return records


def resolve_corpus(corpus_dir: Path | None, corpus_root: Path) -> Path:
    if corpus_dir is not None:
        resolved = corpus_dir.resolve()
        if not (resolved / "manifest.json").is_file():
            raise FileNotFoundError(f"Task 02 corpus manifest missing: {resolved / 'manifest.json'}")
        return resolved
    choices = sorted(path for path in corpus_root.glob("corpus-v*-*")
                     if path.is_dir() and (path / "manifest.json").is_file())
    if len(choices) != 1:
        raise ValueError(
            f"Expected exactly one Task 02 corpus under {corpus_root}; found {len(choices)}. "
            "Pass --corpus-dir PATH to choose an explicit version."
        )
    return choices[0]


def read_verified_corpus(corpus_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], str]:
    manifest_path = corpus_dir / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    dataset_id = manifest.get("dataset_id")
    if not isinstance(dataset_id, str) or VERSION_RE.fullmatch(dataset_id) is None:
        raise ValueError("Invalid Task 02 dataset ID")
    if corpus_dir.name != dataset_id:
        raise ValueError(f"Corpus directory name differs from manifest dataset_id: {corpus_dir}")
    if manifest.get("schema_version") != 1 or manifest.get("semantic_pairs") != 0 or manifest.get("splits") != 0:
        raise ValueError("Expected an unpaired, unsplit Task 02 version 1 corpus")
    files = manifest.get("files")
    if not isinstance(files, dict) or not {"texts.jsonl", "images.jsonl", "summary.json", "unresolved_images.jsonl"}.issubset(files):
        raise ValueError("Missing required files in Task 02 manifest")
    verified = {}
    for name, metadata in files.items():
        if not isinstance(name, str) or Path(name).name != name or name == "manifest.json":
            raise ValueError(f"Unsafe or invalid corpus file name: {name!r}")
        content = (corpus_dir / name).read_bytes()
        expected_size = metadata.get("bytes") if isinstance(metadata, dict) else None
        expected_sha = metadata.get("sha256") if isinstance(metadata, dict) else None
        if len(content) != expected_size or sha256(content) != expected_sha:
            raise ValueError(f"Task 02 source file failed integrity check: {name}")
        verified[name] = content
    texts = load_jsonl(verified["texts.jsonl"], "texts.jsonl")
    images = load_jsonl(verified["images.jsonl"], "images.jsonl")
    unresolved = load_jsonl(verified["unresolved_images.jsonl"], "unresolved_images.jsonl")
    if {r.get("image_id") for r in unresolved} != {
        r.get("image_id") for r in images if not r.get("eligible_for_grouped_split")
    } or len({r.get("image_id") for r in unresolved}) != len(unresolved):
        raise ValueError("Unresolved image list does not match images.jsonl")
    return manifest, texts, images, sha256(manifest_bytes)


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def group_data(texts: list[dict[str, Any]], images: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Use game IDs only for leakage-safe grouping, never as positive pairs."""
    groups: dict[str, dict[str, Any]] = defaultdict(lambda: {"texts": [], "images": []})
    seen_text_games: set[int] = set()
    seen_text_ids: set[str] = set()
    seen_image_ids: set[str] = set()
    text_by_hash: dict[str, str] = {}
    normalized_by_hash: dict[str, str] = {}
    image_by_hash: dict[str, str] = {}
    excluded = []
    for row in texts:
        gid = row.get("game_id")
        group_id = row.get("group_id")
        text_id = row.get("text_id")
        value = row.get("description_clean")
        content_sha = row.get("description_sha256")
        if (type(gid) is not int or gid <= 0 or group_id != f"game:{gid}"
            or not isinstance(text_id, str) or not text_id
            or not isinstance(value, str) or not value.strip()
            or not isinstance(content_sha, str) or content_sha != sha256(value.encode("utf-8"))):
            raise ValueError(f"Invalid Task 02 text record: {text_id}")
        if gid in seen_text_games or text_id in seen_text_ids:
            raise ValueError(f"Repeated text game or text identifier: {text_id}")
        seen_text_games.add(gid)
        seen_text_ids.add(text_id)
        prior = text_by_hash.setdefault(content_sha, group_id)
        if prior != group_id:
            raise ValueError(f"Cross-game identical text: {prior} and {group_id}")
        normalized = sha256(normalize_text(value).encode("utf-8"))
        prior = normalized_by_hash.setdefault(normalized, group_id)
        if prior != group_id:
            raise ValueError(f"Cross-game normalized-identical text: {prior} and {group_id}")
        groups[group_id]["texts"].append(row)
    for row in images:
        image_id = row.get("image_id")
        object_key = row.get("trusted_object_key")
        content_sha = row.get("trusted_object_sha256")
        if (not isinstance(image_id, str) or not image_id
            or image_id != object_key
            or image_id in seen_image_ids
            or not isinstance(content_sha, str) or SHA256_RE.fullmatch(content_sha) is None):
            raise ValueError(f"Invalid or repeated image record: {image_id}")
        seen_image_ids.add(image_id)
        if not row.get("eligible_for_grouped_split"):
            if row.get("group_id") is not None or row.get("game_id") is not None:
                raise ValueError(f"Unresolved image has inconsistent group fields: {image_id}")
            excluded.append({**row, "split_exclusion_reason": "unverified_game_group"})
            continue
        gid = row.get("game_id")
        group_id = row.get("group_id")
        status = row.get("provenance_status")
        if (type(gid) is not int or gid <= 0 or group_id != f"game:{gid}"
            or status not in {"trusted_provenance_verified", "backup_content_verified"}):
            raise ValueError(f"Unverified or inconsistent image group: {image_id}")
        prior = image_by_hash.setdefault(content_sha, group_id)
        if prior != group_id:
            raise ValueError(f"Cross-game identical image bytes: {prior} and {group_id}")
        groups[group_id]["images"].append(row)
    if not groups:
        raise ValueError("No eligible text/image groups to split")
    return dict(groups), excluded


def quotas(total: int, ratios: tuple[float, float, float]) -> dict[str, int]:
    if (total < 0 or len(ratios) != 3
        or any(not math.isfinite(x) or x <= 0 for x in ratios)
        or not math.isclose(sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-9)):
        raise ValueError("Split ratios must be three positive finite numbers summing to 1")
    ideal = [total * x for x in ratios]
    result = [math.floor(x) for x in ideal]
    remaining = total - sum(result)
    for index in sorted(range(3), key=lambda k: (-(ideal[k] - result[k]), k))[:remaining]:
        result[index] += 1
    return dict(zip(SPLITS, result))


def image_band(num_images: int) -> str:
    if num_images == 0:
        return "0"
    if num_images == 1:
        return "1"
    if num_images <= 3:
        return "2-3"
    if num_images <= 7:
        return "4-7"
    return "8+"


def apportion_with_capacity(amount: int, capacity: dict[str, int]) -> dict[str, int]:
    remaining = sum(capacity.values())
    if amount > remaining or amount < 0:
        raise ValueError("Insufficient group quota capacity")
    if amount == 0:
        return {name: 0 for name in SPLITS}
    target = {name: amount * capacity[name] / remaining for name in SPLITS}
    result = {name: min(capacity[name], math.floor(target[name])) for name in SPLITS}
    to_allocate = amount - sum(result.values())
    order = sorted(SPLITS, key=lambda name: (-(target[name] - result[name]), SPLITS.index(name)))
    while to_allocate:
        eligible = next((name for name in order if result[name] < capacity[name]), None)
        if eligible is None:
            raise ValueError("Cannot assign all groups within quotas")
        result[eligible] += 1
        to_allocate -= 1
    return result


def assign_groups(groups: dict[str, dict[str, Any]], seed: int,
                  ratios: tuple[float, float, float] = DEFAULT_RATIOS) -> tuple[dict[str, str], dict[str, Any]]:
    desired = quotas(len(groups), ratios)
    remaining = desired.copy()
    strata = defaultdict(list)
    for group_id, records in groups.items():
        strata[image_band(len(records["images"]))].append(group_id)
    assignments: dict[str, str] = {}
    strata_summary = {}
    # Process image-heavy groups first. Shuffle *within* each image-count band
    # with a stable seed; allocate quotas proportional to the remaining capacity.
    for band in ("8+", "4-7", "2-3", "1", "0"):
        members = sorted(strata[band])
        salt = int.from_bytes(hashlib.sha256(band.encode("utf-8")).digest()[:8], "big")
        random.Random(seed ^ salt).shuffle(members)
        apportioned = apportion_with_capacity(len(members), remaining)
        offset = 0
        for split in SPLITS:
            for group_id in members[offset:offset + apportioned[split]]:
                assignments[group_id] = split
            offset += apportioned[split]
            remaining[split] -= apportioned[split]
        if offset != len(members):
            raise AssertionError("Incomplete stratum assignment")
        strata_summary[band] = {"groups": len(members), **apportioned}
    if len(assignments) != len(groups) or any(remaining.values()):
        raise AssertionError("Invalid final group allocation")
    return assignments, {"target_groups": desired, "image_count_strata": strata_summary}


def create_split_files(source_manifest: dict[str, Any], source_manifest_sha256: str,
                       texts: list[dict[str, Any]], images: list[dict[str, Any]],
                       *, seed: int = 42,
                       ratios: tuple[float, float, float] = DEFAULT_RATIOS) -> tuple[str, dict[str, bytes], dict[str, Any]]:
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    groups, excluded = group_data(texts, images)
    assignments, allocation = assign_groups(groups, seed, ratios)
    split_texts: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLITS}
    split_images: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLITS}
    for group_id in sorted(groups):
        name = assignments[group_id]
        split_texts[name].extend(groups[group_id]["texts"])
        split_images[name].extend(groups[group_id]["images"])
    payload = {}
    summary_splits = {}
    for name in SPLITS:
        split_texts[name].sort(key=lambda row: row["text_id"])
        split_images[name].sort(key=lambda row: row["image_id"])
        group_ids = {group_id for group_id, assigned in assignments.items() if assigned == name}
        grouped_texts = {row["group_id"] for row in split_texts[name]}
        grouped_images = {row["group_id"] for row in split_images[name]}
        summary_splits[name] = {
            "groups": len(group_ids),
            "texts": len(split_texts[name]),
            "images": len(split_images[name]),
            "groups_with_text": len(grouped_texts),
            "groups_with_images": len(grouped_images),
            "groups_with_both": len(grouped_images & grouped_texts),
            "groups_with_only_text": len(grouped_texts - grouped_images),
            "groups_with_only_images": len(grouped_images - grouped_texts),
        }
        payload[f"{name}_texts.jsonl"] = jsonl(split_texts[name])
        payload[f"{name}_images.jsonl"] = jsonl(split_images[name])
    assignment_rows = [
        {"group_id": group_id, "game_id": int(group_id.removeprefix("game:")),
         "split": assignments[group_id], "texts": len(groups[group_id]["texts"]),
         "images": len(groups[group_id]["images"]),
         "image_count_stratum": image_band(len(groups[group_id]["images"]))}
        for group_id in sorted(groups, key=lambda x: int(x.removeprefix("game:")))
    ]
    payload["group_assignments.jsonl"] = jsonl(assignment_rows)
    payload["excluded_images.jsonl"] = jsonl(sorted(excluded, key=lambda row: row["image_id"]))
    summary = {
        "schema_version": SCHEMA_VERSION,
        "source_corpus_id": source_manifest["dataset_id"],
        "source_manifest_sha256": source_manifest_sha256,
        "seed": seed,
        "ratios": dict(zip(SPLITS, ratios)),
        "allocation": allocation,
        "splits": summary_splits,
        "total_groups": len(groups),
        "total_input_texts": len(texts),
        "total_input_images": len(images),
        "total_assigned_texts": sum(info["texts"] for info in summary_splits.values()),
        "total_assigned_images": sum(info["images"] for info in summary_splits.values()),
        "excluded_images": len(excluded),
        "policy": {
            "grouping_field": "verified game_id (leakage prevention only)",
            "image_count_stratification": "0, 1, 2-3, 4-7, 8+ images per game",
            "unverified_images": "excluded from all splits",
            "cross_group_exact_and_normalized_duplicate_checks": True,
            "cross_group_perceptual_near_duplicates_checked": False,
            "candidate_pairs_must_remain_within_the_same_split": True,
            "metadata_used_to_label_positive_pairs": False,
            "semantic_pairs_created": False,
            "text_fragments_created": False,
            "embeddings_generated": False,
        },
    }
    if summary["total_assigned_texts"] != len(texts) or summary["total_assigned_images"] + len(excluded) != len(images):
        raise AssertionError("Split output does not account for all inputs")
    payload["summary.json"] = canonical_json(summary)
    identity = {
        "schema_version": SCHEMA_VERSION,
        "source_corpus_id": source_manifest["dataset_id"],
        "source_manifest_sha256": source_manifest_sha256,
        "seed": seed,
        "ratios": dict(zip(SPLITS, ratios)),
        "content_hashes": {name: sha256(body) for name, body in sorted(payload.items())},
    }
    split_id = f"split-v{SCHEMA_VERSION}-{sha256(canonical_json(identity))[:16]}"
    final_manifest = {
        "split_id": split_id,
        "schema_version": SCHEMA_VERSION,
        "source_corpus_id": source_manifest["dataset_id"],
        "source_manifest_sha256": source_manifest_sha256,
        "files": {name: {"bytes": len(body), "sha256": sha256(body)}
                  for name, body in sorted(payload.items())},
        "immutable": True,
        "positive_pairs": 0,
    }
    payload["manifest.json"] = canonical_json(final_manifest)
    return split_id, payload, summary


def write_local(output_root: Path, split_id: str, payload: dict[str, bytes]) -> Path:
    target = output_root / split_id
    target.mkdir(parents=True, exist_ok=True)
    for name in sorted(name for name in payload if name != "manifest.json") + ["manifest.json"]:
        destination = target / name
        expected = payload[name]
        if destination.exists():
            if destination.read_bytes() != expected:
                raise ValueError(f"Immutable split file has conflicting content: {destination}")
            continue
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        try:
            temporary.write_bytes(expected)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def publish_minio(client: Any, bucket: str, split_id: str, payload: dict[str, bytes]) -> str:
    from botocore.exceptions import ClientError

    try:
        client.head_bucket(Bucket=bucket)
    except ClientError as exc:
        if exc.response["Error"]["Code"] not in {"404", "NoSuchBucket", "NotFound"}:
            raise
        client.create_bucket(Bucket=bucket)
    prefix = f"splits/versions/{split_id}/"
    for name in sorted(name for name in payload if name != "manifest.json") + ["manifest.json"]:
        key = prefix + name
        expected = payload[name]
        try:
            response = client.get_object(Bucket=bucket, Key=key)
        except ClientError as exc:
            if exc.response["Error"]["Code"] not in {"NoSuchKey", "404", "NotFound"}:
                raise
        else:
            try:
                old = response["Body"].read()
            finally:
                response["Body"].close()
            if old != expected:
                raise ValueError(f"Conflicting immutable P2 split in MinIO: s3://{bucket}/{key}")
            continue
        mime = "application/json" if name.endswith(".json") else "application/x-ndjson"
        client.put_object(Bucket=bucket, Key=key, Body=expected, ContentType=mime)
        response = client.get_object(Bucket=bucket, Key=key)
        try:
            verified = response["Body"].read()
        finally:
            response["Body"].close()
        if verified != expected:
            raise ValueError(f"P2 split publication verification failed: s3://{bucket}/{key}")
    return f"s3://{bucket}/{prefix}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, help="Explicit Task 02 corpus version directory")
    parser.add_argument("--corpus-root", type=Path, default=DEFAULT_CORPUS_ROOT,
                        help="Search for a unique Task 02 corpus when --corpus-dir is omitted")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--publish-minio", action="store_true", help="Publish this version to the P2-only p2-dataset bucket")
    parser.add_argument("--p2-bucket", default="p2-dataset")
    args = parser.parse_args(argv)
    try:
        source = resolve_corpus(args.corpus_dir, args.corpus_root)
        source_manifest, texts, images, source_sha = read_verified_corpus(source)
        split_id, payload, summary = create_split_files(
            source_manifest, source_sha, texts, images, seed=args.seed,
            ratios=(args.train_ratio, args.validation_ratio, args.test_ratio),
        )
        directory = write_local(args.output_root, split_id, payload)
        remote = None
        if args.publish_minio:
            from src.common.minio_client import create_minio_client
            remote = publish_minio(create_minio_client(), args.p2_bucket, split_id, payload)
    except Exception as exc:
        print(f"[ERROR] P2 grouped split: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print("\n=== P2 TASK 03: LEAKAGE-SAFE SPLITS ===")
    print(f"Source corpus:    {summary['source_corpus_id']}")
    print(f"Split version:    {split_id}")
    print(f"Seed:             {summary['seed']}")
    for name in SPLITS:
        item = summary["splits"][name]
        print(f"{name:12} {item['groups']:5} games, {item['texts']:5} texts, {item['images']:5} images")
    print(f"Excluded images:  {summary['excluded_images']}")
    print(f"Output:           {directory}")
    if remote:
        print(f"Published:        {remote}")
    print("No positive pairs created; game IDs used only for leakage-safe grouping.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
