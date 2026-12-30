"""Read-only P2 corpus inventory for the ADSBD P1 MinIO + ChromaDB pipeline.

Run from the repository root:
    python -m src.p2.dataset_preparation.inventory

Reads: MinIO Trusted (LIST/GET), local Chroma SQLite (read-only connection).
Writes: only the requested *local* JSON report. Does not create buckets,
modify Trusted, build embeddings, train models, or perform image/text pairing.

The image/text game IDs are inspected only for provenance and diagnostics;
they are NOT used to generate semantic training pairs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any


# Separate profiles documented in the final P1 submission. The Git repository
# contains the small source backup, NOT the large development MinIO/Chroma data.
P1_DEVELOPMENT_REFERENCE = {
    "rawg_game_detail_json": 1000,
    "rawg_screenshots_before_quality": 3968,
    "audio_before_quality": 2000,
    "trusted_images": 3676,
    "trusted_audio": 1973,
}
P1_BACKUP_SOURCE_REFERENCE = {
    "rawg_game_detail_json": 50,
    "rawg_screenshots": 50,
    "audio_files": 16,
}
JINA_TEXT = "texts_jina_clip_v2"
JINA_IMAGE = "images_jina_clip_v2"
CLAP_TEXT = "texts_clap"
CLAP_AUDIO = "audio_clap_center10_v1"
COLLECTIONS = (JINA_TEXT, JINA_IMAGE, CLAP_TEXT, CLAP_AUDIO)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHROMA = PROJECT_ROOT / "data" / "exploitation" / "chroma"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "p2" / "inventory.json"
MAX_EXAMPLES = 15


def sample(items: Any, limit: int = MAX_EXAMPLES) -> list[str]:
    """Produce stable, bounded diagnostic samples, without exposing descriptions."""
    return sorted(map(str, items))[:limit]


def counts_by_extension(keys: list[str]) -> dict[str, int]:
    return dict(sorted(Counter(Path(k).suffix.lower() or "[no extension]" for k in keys).items()))


def s3_keys(client: Any, bucket: str, prefix: str) -> list[str]:
    keys: list[str] = []
    pager = client.get_paginator("list_objects_v2")
    for page in pager.paginate(Bucket=bucket, Prefix=prefix):
        keys.extend(o["Key"] for o in page.get("Contents", []) if not o["Key"].endswith("/"))
    return sorted(set(keys))


def s3_bytes(client: Any, bucket: str, key: str) -> bytes:
    response = client.get_object(Bucket=bucket, Key=key)
    stream = response["Body"]
    try:
        return stream.read()
    finally:
        stream.close()


def file_digest(client: Any, bucket: str, key: str) -> str:
    """Streaming SHA256. Use only if --verify-image-hashes is requested."""
    response = client.get_object(Bucket=bucket, Key=key)
    stream = response["Body"]
    sha = hashlib.sha256()
    try:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    finally:
        stream.close()
    return sha.hexdigest()


def read_trusted_parquets(client: Any, bucket: str, prefix: str, warnings: list[str]) -> dict[str, Any]:
    """Count verified description rows from Trusted, keeping historical captures."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required to inspect Trusted text Parquet files. Install project dependencies.") from exc

    prefix = prefix.rstrip("/") + "/rawg/"
    pattern = re.compile(r"collection_date=(\d{4}-\d{2}-\d{2})/game_details\.parquet$")
    all_keys = s3_keys(client, bucket, prefix)
    parquet_keys = []
    other_parquet = []
    for key in all_keys:
        if pattern.fullmatch(key[len(prefix):]):
            parquet_keys.append(key)
        elif key.lower().endswith(".parquet"):
            other_parquet.append(key)

    records: list[dict[str, Any]] = []
    partitions: list[dict[str, Any]] = []
    for key in parquet_keys:
        day = pattern.fullmatch(key[len(prefix):]).group(1)
        body = s3_bytes(client, bucket, key)
        sha = hashlib.sha256(body).hexdigest()
        checkpoint_key = f"{prefix}manifests/collection_date={day}.json"
        checkpoint_status = "missing"
        try:
            checkpoint = json.loads(s3_bytes(client, bucket, checkpoint_key))
            recorded = (checkpoint.get("outputs") or {}).get(key)
            checkpoint_status = "ok" if recorded == sha else "mismatch"
            if checkpoint_status == "mismatch":
                warnings.append(f"Parquet checksum differs from its Trusted manifest: {key}")
        except Exception as exc:
            # Missing/older manifests should be visible rather than silently ignored.
            warnings.append(f"Cannot verify Trusted text checkpoint for {day}: {type(exc).__name__}")

        table = pq.ParquetFile(pa.BufferReader(body)).read(columns=["id", "description_clean"])
        for idx, row in enumerate(table.to_pylist()):
            game_id = row.get("id")
            description = row.get("description_clean")
            records.append({"game_id": game_id, "date": day, "row": idx,
                            "nonempty": isinstance(description, str) and bool(description.strip()),
                            "length": len(description) if isinstance(description, str) else 0,
                            "trusted_parquet_key": key})
        partitions.append({"collection_date": day, "rows": table.num_rows,
                           "key": key, "checkpoint": checkpoint_status, "sha256": sha})

    all_game_ids = {r["game_id"] for r in records if type(r["game_id"]) is int and r["game_id"] > 0}
    valid = [r for r in records if type(r["game_id"]) is int and r["game_id"] > 0 and r["nonempty"]]
    # The latest capture must be selected BEFORE excluding blank descriptions.
    # Otherwise an old valid description could masquerade as the latest one.
    latest_all: dict[int, dict[str, Any]] = {}
    for r in records:
        if type(r["game_id"]) is not int or r["game_id"] <= 0:
            continue
        prior = latest_all.get(r["game_id"])
        if prior is None or (r["date"], r["row"]) > (prior["date"], prior["row"]):
            latest_all[r["game_id"]] = r
    latest = {gid: row for gid, row in latest_all.items() if row["nonempty"]}
    length_counts = Counter("<50" if r["length"] < 50 else "50-499" if r["length"] < 500 else "500-1999" if r["length"] < 2000 else ">=2000" for r in latest.values())
    return {
        "parquet_partitions": len(parquet_keys),
        "partitions": sorted(partitions, key=lambda x: x["collection_date"]),
        "other_parquet_objects": sample(other_parquet),
        "historical_rows_total": len(records),
        "distinct_game_ids_all_rows": len(all_game_ids),
        "rows_with_nonempty_description_and_valid_id": len(valid),
        "distinct_games_with_usable_latest_description": len(latest),
        "historical_rows_excess_over_latest_games": len(valid) - len(latest),
        "latest_games_with_blank_description": len(latest_all) - len(latest),
        "missing_or_blank_descriptions": sum(not r["nonempty"] for r in records),
        "invalid_game_ids": sum(type(r["game_id"]) is not int or r["game_id"] <= 0 for r in records),
        "latest_description_length_bands": dict(sorted(length_counts.items())),
        # Only internal comparison sets; not serialized into the published report.
        "_all_records": records,
        "_latest_records": latest,
    }


def chroma_metadata(sqlite_path: Path) -> dict[str, Any]:
    """Inspect Chroma catalogue *without* starting PersistentClient or the HNSW index.

    The schema below is used by Chroma's persistent SQLite store. It reads
    metadata rows, NOT vector payloads. Read-only SQLite prevents writes by us.
    """
    if not sqlite_path.is_file():
        raise FileNotFoundError(f"Chroma catalogue not found: {sqlite_path}")
    url = sqlite_path.resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(url, uri=True, timeout=15)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA query_only=ON")
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required = {"collections", "segments", "embeddings", "embedding_metadata"}
        if not required <= tables:
            raise RuntimeError(f"Unsupported Chroma SQLite schema; missing {sorted(required - tables)}")
        col_columns = {r[1] for r in db.execute("PRAGMA table_info(collections)")}
        collections = []
        for c in db.execute("SELECT * FROM collections ORDER BY name"):
            collections.append({"name": c["name"],
                                "dimension": c["dimension"] if "dimension" in col_columns else None})
        data: dict[str, Any] = {"collections": collections, "_rows": {}}
        for name in COLLECTIONS:
            q = """
                SELECT e.embedding_id AS item_id, m.key AS meta_key,
                       m.string_value, m.int_value, m.float_value, m.bool_value
                FROM embeddings AS e
                JOIN segments AS s ON e.segment_id = s.id
                JOIN collections AS c ON s.collection = c.id
                LEFT JOIN embedding_metadata AS m ON m.id = e.id
                WHERE c.name = ?
                ORDER BY e.id
            """
            entries: dict[str, dict[str, Any]] = {}
            for row in db.execute(q, (name,)):
                item = entries.setdefault(str(row["item_id"]), {})
                key = row["meta_key"]
                if key is None:
                    continue
                for field in ("string_value", "int_value", "float_value", "bool_value"):
                    value = row[field]
                    if value is not None:
                        item[key] = bool(value) if field == "bool_value" else value
                        break
            data["_rows"][name] = entries
        return data
    finally:
        db.close()


def summarize_collection(name: str, entries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    games = {m.get("game_id") for m in entries.values() if m.get("game_id") is not None}
    dates = sorted({str(m["collection_date"]) for m in entries.values() if m.get("collection_date")})
    prefixes = sorted({str(m.get("model_id")) for m in entries.values() if m.get("model_id")})
    revisions = sorted({str(m.get("model_revision")) for m in entries.values() if m.get("model_revision")})
    return {"embeddings": len(entries), "distinct_game_ids_in_metadata": len(games),
            "distinct_asset_ids_in_metadata": len({m["asset_id"] for m in entries.values() if m.get("asset_id") is not None}),
            "collection_dates": dates, "model_ids": prefixes, "model_revisions": revisions,
            "missing_trusted_object_key": sum(not m.get("trusted_object_key") for m in entries.values())}


def compare_sources(trusted_images: list[str], trusted_audio: list[str],
                    text: dict[str, Any], index: dict[str, Any], trusted_bucket: str,
                    client: Any, verify_image_hashes: bool,
                    warnings: list[str]) -> dict[str, Any]:
    images = set(trusted_images)
    image_rows = index["_rows"][JINA_IMAGE]
    image_links = {m["trusted_object_key"]: m for m in image_rows.values() if m.get("trusted_object_key")}
    indexed_keys = set(image_links)
    images_without_embeddings = images - indexed_keys
    embeddings_with_missing_images = indexed_keys - images
    if images_without_embeddings:
        warnings.append(f"{len(images_without_embeddings)} Trusted images are not referenced in Jina image embeddings")
    if embeddings_with_missing_images:
        warnings.append(f"{len(embeddings_with_missing_images)} indexed images are absent from Trusted")
    wrong_bucket = sum(m.get("trusted_bucket") != trusted_bucket for m in image_rows.values())
    if wrong_bucket:
        warnings.append(f"{wrong_bucket} image embeddings reference an unexpected Trusted bucket")
    duplicate_references = len(image_rows) - len(indexed_keys)
    if duplicate_references > 0:
        warnings.append(f"{duplicate_references} image embedding rows do not map one-to-one to unique Trusted keys (including missing keys)")

    hash_stats: dict[str, Any] = {"enabled": verify_image_hashes, "verified": 0,
                                  "mismatched": 0, "mismatch_examples": [], "unverified_due_to_error": 0}
    if verify_image_hashes:
        for key in sorted(indexed_keys & images):
            expected = image_links[key].get("trusted_object_sha256")
            if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
                hash_stats["unverified_due_to_error"] += 1
                continue
            try:
                actual = file_digest(client, trusted_bucket, key)
            except Exception as exc:
                hash_stats["unverified_due_to_error"] += 1
                warnings.append(f"Could not hash image {key}: {type(exc).__name__}")
                continue
            hash_stats["verified"] += 1
            if actual != expected:
                hash_stats["mismatched"] += 1
                if len(hash_stats["mismatch_examples"]) < MAX_EXAMPLES:
                    hash_stats["mismatch_examples"].append(key)
        if hash_stats["mismatched"]:
            warnings.append(f"{hash_stats['mismatched']} Trusted image hashes differ from indexed source hashes")

    # Text embeddings may include historical game captures; compare (game,date)
    # rather than assuming one vector per game. Exclude invalid/blank Trusted rows.
    trusted_pairs = {(r["game_id"], r["date"]) for r in text["_all_records"]
                     if type(r["game_id"]) is int and r["game_id"] > 0 and r["nonempty"]}
    indexed_pairs = {(m.get("game_id"), str(m.get("collection_date")))
                     for m in index["_rows"][JINA_TEXT].values()
                     if m.get("game_id") is not None and m.get("collection_date")}
    text_missing_from_index = trusted_pairs - indexed_pairs
    index_missing_from_text = indexed_pairs - trusted_pairs
    if text_missing_from_index:
        warnings.append(f"{len(text_missing_from_index)} Trusted game/date records have no Jina text embedding")
    if index_missing_from_text:
        warnings.append(f"{len(index_missing_from_text)} Jina text game/date entries do not match Trusted text")

    latest_games = set(text["_latest_records"])
    indexed_game_ids = {m.get("game_id") for m in index["_rows"][JINA_IMAGE].values() if m.get("game_id") is not None}
    return {
        "images": {
            "trusted_files": len(images), "indexed_entries": len(image_rows),
            "indexed_unique_trusted_keys": len(indexed_keys),
            "trusted_images_not_indexed": len(images_without_embeddings),
            "trusted_images_not_indexed_examples": sample(images_without_embeddings),
            "indexed_images_missing_in_trusted": len(embeddings_with_missing_images),
            "indexed_images_missing_in_trusted_examples": sample(embeddings_with_missing_images),
            "indexed_rows_with_wrong_bucket": wrong_bucket,
            "duplicate_or_missing_index_source_references": max(0, duplicate_references),
            "hash_verification": hash_stats,
            "images_with_metadata_game_id": sum(m.get("game_id") is not None for m in image_rows.values()),
            "image_metadata_game_ids_also_have_usable_text": len(indexed_game_ids & latest_games),
        },
        "texts": {
            "trusted_game_date_records": len(trusted_pairs),
            "jina_index_game_date_records": len(indexed_pairs),
            "trusted_game_dates_not_indexed": len(text_missing_from_index),
            "trusted_game_dates_not_indexed_examples": sample(text_missing_from_index),
            "indexed_game_dates_absent_in_trusted": len(index_missing_from_text),
            "indexed_game_dates_absent_in_trusted_examples": sample(index_missing_from_text),
        },
        "audio": {"trusted_flac_files": len(trusted_audio),
                  "clap_audio_embeddings": len(index["_rows"][CLAP_AUDIO]),
                  "clap_text_embeddings": len(index["_rows"][CLAP_TEXT])},
    }


def inventory_repository_backup(project_root: Path) -> dict[str, Any]:
    """Count original, versioned backup sources; do not confuse them with Trusted."""
    backup = project_root / "backup_data"
    if not backup.is_dir():
        return {"present": False, "note": "Backup sources were not found in this checkout."}
    paths = {
        "rawg_game_detail_json": backup / "texts" / "raw_api" / "rawg" / "game_details",
        "rawg_screenshots": backup / "rawg" / "images",
        "audio_files": backup / "audio" / "raw" / "files",
    }
    suffixes = {"rawg_game_detail_json": {".json"},
                "rawg_screenshots": {".jpg", ".jpeg", ".png", ".webp"},
                "audio_files": {".mp3", ".ogg", ".wav", ".flac"}}
    counts = {name: sum(p.is_file() and p.suffix.lower() in suffixes[name]
                        for p in folder.rglob("*")) if folder.is_dir() else 0
              for name, folder in paths.items()}
    return {"present": True, "source_counts": counts,
            "matches_documented_backup": counts == P1_BACKUP_SOURCE_REFERENCE,
            "note": "These are original source files shipped with the repository, not Trusted data or indexed embeddings."}


def reference_comparison(image_count: int, audio_count: int, *,
                         expect_development: bool, warnings: list[str]) -> dict[str, Any]:
    checks = {
        "trusted_images": {"observed": image_count,
                           "development_expected": P1_DEVELOPMENT_REFERENCE["trusted_images"]},
        "trusted_audio": {"observed": audio_count,
                          "development_expected": P1_DEVELOPMENT_REFERENCE["trusted_audio"]},
    }
    for kind, check in checks.items():
        check["matches_development"] = check["observed"] == check["development_expected"]
        if expect_development and not check["matches_development"]:
            warnings.append(f"Development snapshot mismatch for {kind}: "
                            f"expected {check['development_expected']}, observed {check['observed']}")
    return {"profile_enforced": "development" if expect_development else "none",
            "checks": checks,
            "note": "The P1 development dataset was much larger than the 50/50/16 raw source backup. "
                    "Differences are diagnostic unless --expect-development was requested; "
                    "backup raw counts are not expected Trusted counts."}


def run_inventory(chroma_path: Path, verify_image_hashes: bool, *, expect_development: bool = False) -> dict[str, Any]:
    # Imports happen at run time, so --help works without loading the pipeline.
    from src.common.config import load_storage_config
    from src.common.minio_client import create_minio_client

    storage = load_storage_config()
    trusted_bucket = storage["buckets"]["trusted"]
    trusted_text_prefix = storage["trusted"]["texts_prefix"]
    client = create_minio_client()
    client.head_bucket(Bucket=trusted_bucket)

    warnings: list[str] = []
    images = [k for k in s3_keys(client, trusted_bucket, "images/")
              if Path(k).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    audio = [k for k in s3_keys(client, trusted_bucket, "audio/") if k.lower().endswith(".flac")]
    text = read_trusted_parquets(client, trusted_bucket, trusted_text_prefix, warnings)
    index = chroma_metadata(chroma_path / "chroma.sqlite3")
    for name in COLLECTIONS:
        if name not in {c["name"] for c in index["collections"]}:
            warnings.append(f"Expected Chroma collection is missing: {name}")

    compare = compare_sources(images, audio, text, index, trusted_bucket, client,
                              verify_image_hashes, warnings)
    reference_check = reference_comparison(len(images), len(audio),
                                          expect_development=expect_development, warnings=warnings)

    # These are intentionally NOT joined into training pairs.
    text.pop("_all_records")
    text.pop("_latest_records")
    report = {
        "inventory_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "read_only_sources": {"minio_bucket": trusted_bucket,
                              "text_prefix": trusted_text_prefix.rstrip("/") + "/rawg/",
                              "image_prefix": "images/", "audio_prefix": "audio/",
                              "chroma_sqlite": str((chroma_path / "chroma.sqlite3").resolve()),
                              "model_inference_performed": False, "pairs_generated": False},
        "trusted": {"images": {"count": len(images), "extensions": counts_by_extension(images)},
                    "audio": {"flac_count": len(audio)}, "texts": text},
        "chroma": {"collections": index["collections"],
                   "summaries": {name: summarize_collection(name, index["_rows"][name]) for name in COLLECTIONS},
                   "note": "Counts extracted from read-only SQLite metadata; HNSW index consistency not tested."},
        "cross_checks": compare,
        "p1_reference": {
            "development": P1_DEVELOPMENT_REFERENCE,
            "backup_original_sources": P1_BACKUP_SOURCE_REFERENCE,
            "repository_backup": inventory_repository_backup(PROJECT_ROOT),
            "trusted_vs_development": reference_check,
        },
        "warnings": sorted(set(warnings)),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chroma-path", type=Path, default=Path(os.getenv("ADSBD_CHROMA_PATH", str(DEFAULT_CHROMA))),
                        help="Existing Chroma directory (default: data/exploitation/chroma)")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT, help="Local JSON report path")
    parser.add_argument("--verify-image-hashes", action="store_true", help="Download and SHA256 all indexed Trusted images; much slower")
    parser.add_argument("--expect-development", action="store_true", help="Warn if Trusted counts differ from the large P1 development snapshot (3676 images / 1973 audio); do not use for the 50/50/16 backup")
    args = parser.parse_args(argv)
    try:
        result = run_inventory(args.chroma_path.resolve(), args.verify_image_hashes,
                               expect_development=args.expect_development)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    except Exception as exc:
        print(f"[ERROR] Inventory failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print("\n=== P2 READ-ONLY INVENTORY ===")
    print(f"Trusted images:         {result['trusted']['images']['count']} (large development snapshot: 3676)")
    print(f"Trusted audio FLAC:     {result['trusted']['audio']['flac_count']} (large development snapshot: 1973)")
    bk = result['p1_reference']['repository_backup']
    if bk.get('present'):
        print(f"Repository raw backup: {bk['source_counts']} (NOT Trusted)")
    print(f"Trusted text rows:      {result['trusted']['texts']['historical_rows_total']}")
    print(f"Unique usable games:    {result['trusted']['texts']['distinct_games_with_usable_latest_description']}")
    for name, info in result["chroma"]["summaries"].items():
        print(f"Chroma {name}: {info['embeddings']} embeddings")
    print(f"Trusted images not indexed in Jina: {result['cross_checks']['images']['trusted_images_not_indexed']}")
    print(f"Indexed image keys absent in Trusted: {result['cross_checks']['images']['indexed_images_missing_in_trusted']}")
    print(f"Warnings: {len(result['warnings'])}")
    for warning in result["warnings"][:10]:
        print(f"  [WARN] {warning}")
    if len(result["warnings"]) > 10:
        print(f"  ... and {len(result['warnings']) - 10} more (see JSON)")
    print(f"JSON report: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
