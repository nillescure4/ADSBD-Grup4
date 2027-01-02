"""Build an immutable, provenance-audited P2 source corpus from P1 Trusted.

This task does not pair images with descriptions or create train/val/test splits.
P1 MinIO buckets and ChromaDB are read-only; outputs are local and optionally
published to a separate P2 MinIO bucket.

Run from the repository root:
    python -m src.p2.dataset_preparation.build_corpus
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Any, Callable

from src.p2.dataset_preparation.inventory import chroma_metadata

VERSION = 1
IMAGE_COLLECTION = "images_jina_clip_v2"
TEXT_COLLECTION = "texts_jina_clip_v2"
HEX_SHA = re.compile(r"[a-f0-9]{64}\Z")
DATE_PATTERN = re.compile(r"collection_date=(\d{4}-\d{2}-\d{2})/game_details\.parquet\Z")
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "p2" / "dataset_preparation"
DEFAULT_CHROMA = PROJECT_ROOT / "data" / "exploitation" / "chroma"
P2_BUCKET = "p2-dataset"
P2_PREFIX = "corpus/versions"


def digest(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8") for row in rows)


def s3_read(client: Any, bucket: str, key: str) -> bytes:
    response = client.get_object(Bucket=bucket, Key=key)
    try:
        return response["Body"].read()
    finally:
        response["Body"].close()


def s3_list(client: Any, bucket: str, prefix: str) -> dict[str, dict[str, Any]]:
    result = {}
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            key = item["Key"]
            if key.endswith("/"):
                continue
            if key in result:
                raise ValueError(f"Duplicate MinIO listing key: {key}")
            result[key] = {"etag": str(item.get("ETag", "")).strip('"'),
                           "size": item.get("Size")}
    return result


def default_decode_parquet(body: bytes) -> tuple[list[dict[str, Any]], int]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.ParquetFile(pa.BufferReader(body)).read(columns=["id", "description_clean"])
    return table.to_pylist(), table.num_rows


def load_latest_texts(client: Any, bucket: str, texts_prefix: str,
                      indexed: dict[str, dict[str, Any]],
                      decode_parquet: Callable[[bytes], tuple[list[dict[str, Any]], int]] | None = None
                      ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select latest capture first; never fall back to an older nonempty text."""
    decoder = decode_parquet or default_decode_parquet
    prefix = texts_prefix.strip("/") + "/rawg/"
    all_objects = s3_list(client, bucket, prefix)
    found = []
    for key in all_objects:
        match = DATE_PATTERN.fullmatch(key[len(prefix):])
        if match:
            found.append((match[1], key))
    if not found:
        raise ValueError(f"No Trusted text Parquet files under {bucket}/{prefix}")

    snapshots: dict[tuple[int, str], dict[str, Any]] = {}
    partitions = []
    invalid_id = 0
    for day, key in sorted(found):
        body = s3_read(client, bucket, key)
        parquet_sha = digest(body)
        checkpoint_key = f"{prefix}manifests/collection_date={day}.json"
        checkpoint_bytes = s3_read(client, bucket, checkpoint_key)
        checkpoint = json.loads(checkpoint_bytes)
        if (checkpoint.get("outputs") or {}).get(key) != parquet_sha:
            raise ValueError(f"Trusted text checkpoint SHA-256 mismatch: {key}")
        rows, num_rows = decoder(body)
        if num_rows != len(rows) or checkpoint.get("rows") != num_rows:
            raise ValueError(f"Trusted checkpoint row count mismatch: {key}")
        partitions.append({"date": day, "key": key, "sha256": parquet_sha,
                           "checkpoint_key": checkpoint_key, "checkpoint_sha256": digest(checkpoint_bytes),
                           "rows": num_rows})
        for row_index, row in enumerate(rows):
            game_id = row.get("id")
            if type(game_id) is not int or game_id <= 0:
                invalid_id += 1
                continue
            text = row.get("description_clean")
            if text is not None and not isinstance(text, str):
                raise ValueError(f"Non-string description for game {game_id} in {key}")
            signature = (game_id, day)
            if signature in snapshots:
                raise ValueError(f"Repeated Trusted game/date {signature}")
            snapshots[signature] = {
                "game_id": game_id, "collection_date": day,
                "text": text if text is not None else "", "row_index": row_index,
                "trusted_object_key": key, "trusted_parquet_sha256": parquet_sha,
            }
    if invalid_id:
        raise ValueError(f"Trusted data contains {invalid_id} invalid game IDs")

    indexed_by_game_day: dict[tuple[int, str], dict[str, Any]] = {}
    for metadata in indexed.values():
        gid, date = metadata.get("game_id"), metadata.get("collection_date")
        if type(gid) is int and isinstance(date, str):
            key = (gid, date)
            if key in indexed_by_game_day:
                raise ValueError(f"Multiple Jina text embeddings for {key}")
            indexed_by_game_day[key] = metadata

    latest: dict[int, dict[str, Any]] = {}
    for (gid, day), row in sorted(snapshots.items()):
        if gid not in latest or day > latest[gid]["collection_date"]:
            latest[gid] = row

    texts = []
    blank_latest = []
    for gid, row in sorted(latest.items()):
        value = row["text"]
        if not value.strip():
            blank_latest.append(gid)
            continue
        meta = indexed_by_game_day.get((gid, row["collection_date"]))
        text_sha = digest(value.encode("utf-8"))
        if meta is None:
            index_status = "missing"
        elif (meta.get("text_sha256") != text_sha
              or meta.get("trusted_object_key") != row["trusted_object_key"]
              or meta.get("trusted_object_sha256") != row["trusted_parquet_sha256"]
              or meta.get("trusted_row") != row["row_index"]):
            index_status = "stale"
        else:
            index_status = "verified_metadata"
        texts.append({
            "text_id": f"rawg:{gid}:{row['collection_date']}",
            "game_id": gid,  # grouping only; NOT a positive image/text label
            "group_id": f"game:{gid}",
            "collection_date": row["collection_date"],
            "description_clean": value,
            "description_sha256": text_sha,
            "trusted_bucket": bucket,
            "trusted_object_key": row["trusted_object_key"],
            "trusted_object_sha256": row["trusted_parquet_sha256"],
            "trusted_row": row["row_index"],
            "full_description_jina_status": index_status,
        })
    stats = {"partitions": partitions, "historical_rows": len(snapshots),
             "latest_games_total": len(latest), "latest_blank_game_ids": blank_latest,
             "latest_usable_games": len(texts),
             "jina_full_description_status": dict(sorted(Counter(r["full_description_jina_status"] for r in texts).items()))}
    return texts, stats


def load_image_provenance(client: Any, bucket: str, key: str) -> dict[str, dict[str, Any]]:
    """Read exact P1 Trusted provenance; missing key is a recoverable condition."""
    try:
        body = s3_read(client, bucket, key)
    except Exception as exc:
        # Never swallow transport/auth errors as missing provenance.
        from botocore.exceptions import ClientError
        if not isinstance(exc, ClientError) or exc.response["Error"]["Code"] not in {"NoSuchKey", "404", "NotFound"}:
            raise
        return {}
    provenance = {}
    for line in body.splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        object_key = record.get("object_key")
        if not isinstance(object_key, str) or object_key in provenance:
            raise ValueError(f"Invalid or duplicate image provenance key: {object_key}")
        provenance[object_key] = record
    return provenance


def load_trusted_images(client: Any, bucket: str,
                        indexed: dict[str, dict[str, Any]],
                        provenance: dict[str, dict[str, Any]],
                        verify_all_hashes: bool = False
                        ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    objects = s3_list(client, bucket, "images/")
    image_keys = sorted(k for k in objects if PurePosixPath(k).suffix.lower() in IMAGE_TYPES)
    by_key: dict[str, dict[str, Any]] = {}
    for record in indexed.values():
        key = record.get("trusted_object_key")
        if not isinstance(key, str):
            continue
        if key in by_key:
            raise ValueError(f"Multiple Jina image embeddings for Trusted key: {key}")
        by_key[key] = record
    output = []
    checks = Counter()
    for key in image_keys:
        etag = objects[key]["etag"]
        metadata = by_key.get(key)
        source_sha = metadata.get("trusted_object_sha256") if metadata else None
        if metadata is not None and (metadata.get("trusted_bucket") != bucket or metadata.get("etag") != etag):
            raise ValueError(f"Indexed image refers to stale Trusted object: {key}")
        if source_sha is not None and (not isinstance(source_sha, str) or HEX_SHA.fullmatch(source_sha) is None):
            raise ValueError(f"Invalid stored image SHA-256: {key}")
        if verify_all_hashes or source_sha is None:
            computed_sha = digest(s3_read(client, bucket, key))
            checks["content_sha256_verified"] += 1
            if source_sha is not None and computed_sha != source_sha:
                raise ValueError(f"Image content differs from Jina metadata: {key}")
            source_sha = computed_sha
        else:
            checks["content_sha256_from_jina_metadata"] += 1
        source_record = provenance.get(key)
        status = "unresolved"
        game_id = None
        if source_record:
            valid_gid = (type(source_record.get("game_id")) is int
                         and source_record["game_id"] > 0)
            if (source_record.get("etag") == etag
                and source_record.get("sha256") == source_sha
                and valid_gid):
                game_id = source_record["game_id"]
                status = "trusted_provenance_verified"
                if metadata and metadata.get("game_id") not in (None, game_id):
                    raise ValueError(f"Chroma/Trusted image game ID conflict: {key}")
            else:
                checks["stale_or_invalid_provenance"] += 1
        output.append({
            "image_id": key,
            "trusted_bucket": bucket,
            "trusted_object_key": key,
            "trusted_object_sha256": source_sha,
            "trusted_etag": etag,
            "size_bytes": objects[key]["size"],
            "game_id": game_id,
            "group_id": f"game:{game_id}" if game_id is not None else None,
            "provenance_status": status,
            "eligible_for_grouped_split": game_id is not None,
            "jina_image_indexed": metadata is not None,
            "jina_model_id": metadata.get("model_id") if metadata else None,
            "jina_model_revision": metadata.get("model_revision") if metadata else None,
            "original_raw_sha256": source_record.get("raw_sha256") if status == "trusted_provenance_verified" else None,
            "landing_object_key": source_record.get("landing_object_key") if status == "trusted_provenance_verified" else None,
        })
    # Missing indexed objects do not silently enter the dataset.
    extra_index = sorted(set(by_key) - set(image_keys))
    if extra_index:
        raise ValueError(f"Jina image index contains {len(extra_index)} objects absent in Trusted, e.g. {extra_index[:3]}")
    return output, {"image_hash_checks": dict(sorted(checks.items())),
                    "provenance_records_in_trusted": len(provenance),
                    "trusted_images": len(output)}


def recover_backup_image_provenance(client: Any, bucket: str, images: list[dict[str, Any]],
                                    backup_root: Path,
                                    converter: Callable[[bytes], bytes] | None = None) -> dict[str, Any]:
    """Recover grouping ONLY by verified RAWG original bytes and exact P1 JPEG conversion.

    A backup game_id is never attached from a filename or semantic similarity.
    """
    manifest = backup_root / "manifests" / "images.jsonl"
    if not manifest.is_file():
        return {"backup_available": False, "source_files_checked": 0,
                "trusted_content_matches": 0, "new_image_groups_verified": 0,
                "unmatched_backup_sources": 0, "ambiguous_matches": 0}
    if converter is None:
        from src.formatting.images.persistent_to_formatted import convert_to_jpeg
        converter = convert_to_jpeg
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for image in images:
        if image["trusted_object_sha256"]:
            by_hash[image["trusted_object_sha256"]].append(image)

    # Load and verify ALL source records before assigning any game IDs. If a
    # canonical image belongs to multiple source games, leave it unresolved.
    source_by_digest: dict[str, list[dict[str, Any]]] = defaultdict(list)
    checked_count = 0
    for line_no, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        gid = row.get("source_game_id")
        raw_path = row.get("local_path")
        expected = row.get("sha256")
        if type(gid) is not int or gid <= 0 or not isinstance(raw_path, str) or not HEX_SHA.fullmatch(str(expected)):
            raise ValueError(f"Malformed backup image manifest line {line_no}")
        relative = Path(raw_path.replace("\\", "/"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe backup image path in line {line_no}")
        fullpath = (backup_root / relative).resolve()
        if not fullpath.is_relative_to(backup_root.resolve()) or not fullpath.is_file():
            raise FileNotFoundError(f"Backup manifest source missing: {fullpath}")
        source = fullpath.read_bytes()
        if digest(source) != expected:
            raise ValueError(f"Backup image source hash mismatch: {fullpath}")
        checked_count += 1
        converted_sha = digest(converter(source))
        source_by_digest[converted_sha].append({
            "game_id": gid, "sha256": expected,
            "relative_path": relative.as_posix(),
        })

    new_groups = []
    matched_keys: set[str] = set()
    unmatched = ambiguous = 0
    for converted_sha, source_records in sorted(source_by_digest.items()):
        count = len(source_records)
        candidates = by_hash.get(converted_sha, [])
        if not candidates:
            unmatched += count
            continue
        if len(candidates) != 1 or len({row["game_id"] for row in source_records}) != 1:
            ambiguous += count
            continue
        image = candidates[0]
        key = image["trusted_object_key"]
        if key in matched_keys:
            ambiguous += count
            continue
        if digest(s3_read(client, bucket, key)) != converted_sha:
            raise ValueError(f"Backup candidate has a stale indexed hash: {key}")
        row = source_records[0]
        gid = row["game_id"]
        if image["game_id"] is not None and image["game_id"] != gid:
            raise ValueError(f"Backup/Trusted image game ID conflict: {key}")
        matched_keys.add(key)
        if image["game_id"] is None:
            new_groups.append((image, gid, row))

    for image, gid, row in new_groups:
        image["game_id"] = gid
        image["group_id"] = f"game:{gid}"
        image["eligible_for_grouped_split"] = True
        image["provenance_status"] = "backup_content_verified"
        image["original_raw_sha256"] = row["sha256"]
        image["backup_source_path"] = f"backup_data/rawg/{row['relative_path']}"

    return {"backup_available": True, "source_files_checked": checked_count,
            "trusted_content_matches": len(matched_keys),
            "new_image_groups_verified": len(new_groups),
            "unmatched_backup_sources": unmatched, "ambiguous_matches": ambiguous}



def validate_inventory(inventory_path: Path | None, texts: list[dict[str, Any]],
                       images: list[dict[str, Any]], text_stats: dict[str, Any]) -> dict[str, Any]:
    if inventory_path is None or not inventory_path.is_file():
        return {"checked": False, "reason": "Inventory report not found or not provided"}
    reference = json.loads(inventory_path.read_text(encoding="utf-8"))
    actual = {"images": len(images), "latest_usable_texts": len(texts),
              "historical_text_rows": text_stats["historical_rows"]}
    expected = {"images": reference["trusted"]["images"]["count"],
                "latest_usable_texts": reference["trusted"]["texts"]["distinct_games_with_usable_latest_description"],
                "historical_text_rows": reference["trusted"]["texts"]["historical_rows_total"]}
    if actual != expected:
        raise ValueError(f"P1 sources changed since inventory: actual={actual}, inventory={expected}. Re-run Task 01")
    verified = {p["key"]: p["sha256"] for p in text_stats["partitions"]}
    for partition in reference["trusted"]["texts"]["partitions"]:
        if verified.get(partition["key"]) != partition["sha256"]:
            raise ValueError(f"Trusted text content changed since inventory: {partition['key']}")
    return {"checked": True, "counts_match": True, "trusted_parquet_hashes_match": True}


def build_corpus(client: Any, storage: dict[str, Any],
                 index: dict[str, Any], repo_root: Path,
                 *, verify_all_image_hashes: bool = False,
                 recover_backup: bool = True,
                 inventory_path: Path | None = None,
                 decode_parquet: Callable[[bytes], tuple[list[dict[str, Any]], int]] | None = None,
                 backup_converter: Callable[[bytes], bytes] | None = None
                 ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    bucket = storage["buckets"]["trusted"]
    index_rows = index["_rows"]
    texts, text_stats = load_latest_texts(client, bucket, storage["trusted"]["texts_prefix"],
                                         index_rows.get(TEXT_COLLECTION, {}), decode_parquet=decode_parquet)
    provenance_key = storage.get("trusted", {}).get("images_provenance_key", "provenance/images.jsonl")
    provenance = load_image_provenance(client, bucket, provenance_key)
    images, image_stats = load_trusted_images(client, bucket, index_rows.get(IMAGE_COLLECTION, {}),
                                            provenance, verify_all_hashes=verify_all_image_hashes)
    inventory_check = validate_inventory(inventory_path, texts, images, text_stats)
    backup_stats = {"backup_available": False, "source_files_checked": 0,
                    "trusted_content_matches": 0, "new_image_groups_verified": 0,
                    "unmatched_backup_sources": 0, "ambiguous_matches": 0}
    if recover_backup:
        backup_stats = recover_backup_image_provenance(
            client, bucket, images, repo_root / "backup_data" / "rawg", converter=backup_converter)
    unresolved = [image["image_id"] for image in images if not image["eligible_for_grouped_split"]]
    no_index = [image["image_id"] for image in images if not image["jina_image_indexed"]]
    text_ids = {t["game_id"] for t in texts}
    grouped_images_with_text = sum(image["game_id"] in text_ids for image in images if image["game_id"] is not None)
    text_digest_groups: dict[str, list[int]] = defaultdict(list)
    for item in texts:
        text_digest_groups[item["description_sha256"]].append(item["game_id"])
    repeated_texts = [game_ids for game_ids in text_digest_groups.values() if len(game_ids) > 1]
    image_digest_groups: dict[str, list[str]] = defaultdict(list)
    for item in images:
        image_digest_groups[item["trusted_object_sha256"]].append(item["image_id"])
    repeated_images = [keys for keys in image_digest_groups.values() if len(keys) > 1]
    summary = {
        "schema_version": VERSION,
        "source_bucket": bucket,
        "source_provenance_key": provenance_key,
        "text": text_stats,
        "image": {**image_stats,
                  "grouping_status": dict(sorted(Counter(i["provenance_status"] for i in images).items())),
                  "images_with_verified_group": len(images) - len(unresolved),
                  "images_without_verified_group": len(unresolved),
                  "unresolved_examples": unresolved[:20],
                  "images_missing_jina_embedding": len(no_index),
                  "missing_jina_examples": no_index[:20],
                  "images_with_verified_group_and_usable_text": grouped_images_with_text},
        "duplicate_diagnostics": {
            "identical_text_content_across_games": len(repeated_texts),
            "identical_text_game_groups_examples": repeated_texts[:10],
            "identical_image_content_sets": len(repeated_images),
            "identical_image_key_groups_examples": repeated_images[:10],
        },
        "backup_recovery": backup_stats,
        "inventory_cross_check": inventory_check,
        "source_model_revisions": sorted({image["jina_model_revision"] for image in images
                                          if image["jina_model_revision"] is not None}),
        "policy": {
            "text_selection": "newest Trusted collection_date per game, no older fallback",
            "image_selection": "every Trusted image with valid supported suffix",
            "grouping": "Trusted provenance or cryptographically verified backup bytes only",
            "unknown_group": "retain in corpus; exclude from grouped split until resolved",
            "text_image_pairs_created": False,
            "splits_created": False,
            "image_embeddings_generated": False,
            "text_fragment_embeddings_generated": False,
        },
    }
    return texts, images, summary


def build_files(texts: list[dict[str, Any]], images: list[dict[str, Any]],
                summary: dict[str, Any]) -> tuple[str, dict[str, bytes]]:
    texts = sorted(texts, key=lambda row: row["game_id"])
    images = sorted(images, key=lambda row: row["image_id"])
    unresolved = [image for image in images if not image["eligible_for_grouped_split"]]
    payload = {
        "texts.jsonl": jsonl_bytes(texts),
        "images.jsonl": jsonl_bytes(images),
        "unresolved_images.jsonl": jsonl_bytes(unresolved),
        "summary.json": json_bytes(summary),
    }
    identity = {"schema_version": VERSION,
                "texts_sha256": digest(payload["texts.jsonl"]),
                "images_sha256": digest(payload["images.jsonl"]),
                "summary_sha256": digest(payload["summary.json"]),
                "policy": summary["policy"]}
    dataset_id = f"corpus-v{VERSION}-{digest(json_bytes(identity))[:16]}"
    manifest = {"dataset_id": dataset_id,
                "schema_version": VERSION,
                "files": {name: {"sha256": digest(body), "bytes": len(body)}
                          for name, body in sorted(payload.items())},
                "source": "P1 MinIO Trusted + read-only Chroma metadata + verified backup sources",
                "immutable": True,
                "semantic_pairs": 0, "splits": 0}
    payload["manifest.json"] = json_bytes(manifest)
    return dataset_id, payload


def write_local(output_root: Path, dataset_id: str, files: dict[str, bytes]) -> Path:
    output = output_root / dataset_id
    output.mkdir(parents=True, exist_ok=True)
    for name in sorted(name for name in files if name != "manifest.json") + ["manifest.json"]:
        path = output / name
        body = files[name]
        if path.exists():
            if path.read_bytes() != body:
                raise ValueError(f"Immutable corpus version contains conflicting file: {path}")
            continue
        temp = path.with_suffix(path.suffix + ".tmp")
        try:
            temp.write_bytes(body)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    return output


def publish_minio(client: Any, bucket: str, dataset_id: str,
                  files: dict[str, bytes]) -> str:
    from botocore.exceptions import ClientError
    try:
        client.head_bucket(Bucket=bucket)
    except ClientError as exc:
        if exc.response["Error"]["Code"] not in {"404", "NoSuchBucket", "NotFound"}:
            raise
        client.create_bucket(Bucket=bucket)
    prefix = f"{P2_PREFIX}/{dataset_id}/"
    for name in sorted(n for n in files if n != "manifest.json") + ["manifest.json"]:
        key = prefix + name
        expected = files[name]
        try:
            old = s3_read(client, bucket, key)
        except ClientError as exc:
            if exc.response["Error"]["Code"] not in {"NoSuchKey", "404", "NotFound"}:
                raise
        else:
            if old != expected:
                raise ValueError(f"Conflicting published immutable P2 artifact: s3://{bucket}/{key}")
            continue
        mime = "application/json" if name.endswith(".json") else "application/x-ndjson"
        client.put_object(Bucket=bucket, Key=key, Body=expected, ContentType=mime)
        if s3_read(client, bucket, key) != expected:
            raise ValueError(f"Could not verify published artifact: s3://{bucket}/{key}")
    return f"s3://{bucket}/{prefix}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chroma-path", type=Path,
                        default=Path(os.environ.get("ADSBD_CHROMA_PATH", DEFAULT_CHROMA)),
                        help="Existing Chroma directory; read-only SQLite access")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT,
                        help="New versioned local P2 corpus directory")
    parser.add_argument("--inventory", type=Path, default=PROJECT_ROOT / "reports/p2/inventory.json",
                        help="Task 01 inventory report; cross-check if present")
    parser.add_argument("--verify-image-hashes", action="store_true",
                        help="Download and SHA256 all Trusted images rather than relying on Jina metadata")
    parser.add_argument("--skip-backup-recovery", action="store_true",
                        help="Do not attempt verified backup-image provenance recovery")
    parser.add_argument("--publish-minio", action="store_true",
                        help="Publish immutable P2 artifacts to a NEW p2-dataset bucket")
    parser.add_argument("--p2-bucket", default=P2_BUCKET,
                        help="P2-only MinIO bucket when --publish-minio is used")
    args = parser.parse_args(argv)
    try:
        from src.common.config import load_storage_config
        from src.common.minio_client import create_minio_client
        client = create_minio_client()
        storage = load_storage_config()
        client.head_bucket(Bucket=storage["buckets"]["trusted"])
        index = chroma_metadata(args.chroma_path.resolve() / "chroma.sqlite3")
        texts, images, summary = build_corpus(
            client, storage, index, PROJECT_ROOT,
            verify_all_image_hashes=args.verify_image_hashes,
            recover_backup=not args.skip_backup_recovery,
            inventory_path=args.inventory,
        )
        dataset_id, files = build_files(texts, images, summary)
        directory = write_local(args.output_root, dataset_id, files)
        remote = publish_minio(client, args.p2_bucket, dataset_id, files) if args.publish_minio else None
    except Exception as exc:
        print(f"[ERROR] P2 corpus preparation: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print("\n=== P2 TASK 02: VERSIONED CORPUS ===")
    print(f"Dataset:                {dataset_id}")
    print(f"Latest usable texts:    {len(texts)}")
    print(f"Trusted images:         {len(images)}")
    print(f"Verified image groups:  {summary['image']['images_with_verified_group']}")
    print(f"Unresolved image groups:{summary['image']['images_without_verified_group']:>5}")
    print(f"Recovered from backup:  {summary['backup_recovery']['new_image_groups_verified']}")
    print(f"Full-text Jina status:  {summary['text']['jina_full_description_status']}")
    print(f"Output:                 {directory}")
    if remote:
        print(f"Published P2 artifacts: {remote}")
    print("P1 MinIO buckets and ChromaDB: unchanged. No pairs or splits were created.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
