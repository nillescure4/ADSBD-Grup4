"""Publish versioned P2 metadata/datasets to a dedicated MinIO bucket.

The default is a local-only dry run; --publish uploads files and --verify
checks object metadata. P1 Trusted images are never re-uploaded.

Commands (from the repository root):
    python -m src.p2.publication.publish_artifacts
    python -m src.p2.publication.publish_artifacts --publish --bucket p2-dataset
    python -m src.p2.publication.publish_artifacts --verify --bucket p2-dataset

The bucket must exist before publishing. Only files explicitly declared in each
immutable manifest are included (plus the manifest itself). Auxiliary preview
images are not uploaded. Raw human annotations stored outside immutable versions are NOT published.
Only the source sample, verified final benchmark and versioned report are
published via their explicit categories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASE = "data/p2/dataset_preparation"
SOURCES = {
    "corpus": (BASE, r"corpus-v1-[0-9a-f]{16}"),
    "splits": (f"{BASE}/splits", r"split-v1-[0-9a-f]{16}"),
    "fragments": (f"{BASE}/fragments", r"fragments-v1-[0-9a-f]{16}"),
    "candidates": (f"{BASE}/candidates", r"candidates-v1-[0-9a-f]{16}"),
    "audits": (f"{BASE}/audits", r"audit-v1-[0-9a-f]{16}"),
    "pairs": (f"{BASE}/paired_datasets", r"pairs-v1-[0-9a-f]{16}"),
    "augmentation": ("data/p2/augmentation", r"augmentation-v1-[0-9a-f]{16}"),
    "handoff": ("data/p2/training_inputs", r"handoff-v1-[0-9a-f]{16}"),
    "evaluation-samples": ("data/p2/evaluation/samples", r"evalsample-v1-[0-9a-f]{16}"),
    "evaluation-benchmark": ("data/p2/evaluation/benchmarks", r"eval-v1-[0-9a-f]{16}"),
    "data-management-report": ("data/p2/reports", r"dmreport-v1-[0-9a-f]{16}"),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_bucket(bucket: str) -> str:
    """Allow only explicitly identifiable P2 buckets, not P1 zone buckets."""
    if not isinstance(bucket, str) or not re.fullmatch(r"p2-[a-z0-9][a-z0-9.-]{0,59}[a-z0-9]", bucket):
        raise ValueError("The destination must be a dedicated P2 bucket named p2-..., e.g. p2-dataset")
    return bucket


def read_version(version_dir: Path, category: str) -> list[dict[str, Any]]:
    """Read and verify a single immutable version against its own manifest."""
    manifest_file = version_dir / "manifest.json"
    if manifest_file.is_symlink() or not manifest_file.is_file():
        raise ValueError(f"Missing regular manifest: {version_dir}")
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid JSON manifest: {manifest_file}") from exc
    if not isinstance(manifest, dict) or manifest.get("immutable") is not True:
        raise ValueError(f"Artifact must have immutable=true: {manifest_file}")
    indexed_files = manifest.get("files")
    if not isinstance(indexed_files, dict) or not indexed_files:
        raise ValueError(f"Missing file index: {manifest_file}")
    rows = []
    for name in sorted(indexed_files):
        # All existing P2 manifests list files directly under the version folder.
        if (not isinstance(name, str) or not name or Path(name).name != name
                or name in {".", "..", "manifest.json"} or "\\" in name or "/" in name):
            raise ValueError(f"Unsafe manifest entry: {name!r}")
        info = indexed_files[name]
        if not isinstance(info, dict) or not isinstance(info.get("sha256"), str):
            raise ValueError(f"Malformed entry in {manifest_file}: {name}")
        source = version_dir / name
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Missing regular file named in manifest: {source}")
        actual_sha = sha256_file(source)
        actual_size = source.stat().st_size
        if info["sha256"] != actual_sha or info.get("bytes") != actual_size:
            raise ValueError(f"Local SHA/size mismatch; refusing publication: {source}")
        rows.append({"category": category, "version": version_dir.name,
                     "path": str(source), "key": f"p2/dataset-preparation/{category}/{version_dir.name}/{name}",
                     "sha256": actual_sha, "size_bytes": actual_size,
                     "is_manifest": False})
    rows.append({"category": category, "version": version_dir.name,
                 "path": str(manifest_file),
                 "key": f"p2/dataset-preparation/{category}/{version_dir.name}/manifest.json",
                 "sha256": sha256_file(manifest_file),
                 "size_bytes": manifest_file.stat().st_size, "is_manifest": True})
    return rows


def collect(root: Path = PROJECT_ROOT, *, categories: set[str] | None = None) -> list[dict[str, Any]]:
    """Build a publication plan without making any network requests."""
    if categories is not None and not categories.issubset(SOURCES):
        raise ValueError("Unknown publication category")
    rows = []
    for category, (relative, version_pattern) in SOURCES.items():
        if categories is not None and category not in categories:
            continue
        base = root / relative
        if base.is_symlink():
            raise ValueError(f"Symlink category directory: {base}")
        if not base.is_dir():
            continue
        # All standard P2 task outputs are direct children of their category.
        for version_dir in sorted(base.iterdir()):
            if not re.fullmatch(version_pattern, version_dir.name):
                continue
            if version_dir.is_symlink() or not version_dir.is_dir():
                raise ValueError(f"Symlink or invalid version directory: {version_dir}")
            rows.extend(read_version(version_dir, category))
    rows.sort(key=lambda r: (r["category"], r["version"], r["is_manifest"], r["key"]))
    keys = [r["key"] for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate MinIO keys in publication plan")
    return rows


def remote_object(client: Any, bucket: str, key: str) -> dict[str, Any] | None:
    """HEAD an object; absence is distinct from missing hash metadata."""
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except Exception as exc:
        code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def verify_remote_head(head: dict[str, Any], row: dict[str, Any]) -> None:
    sha = head.get("Metadata", {}).get("sha256")
    if sha != row["sha256"]:
        raise ValueError(f"Remote object missing/mismatched SHA metadata; no overwrite: {row['key']}")
    if "ContentLength" in head and head["ContentLength"] != row["size_bytes"]:
        raise ValueError(f"Remote object size mismatch; no overwrite: {row['key']}")


def publish(client: Any, bucket: str, rows: list[dict[str, Any]],
            *, verify_only: bool = False) -> dict[str, int]:
    """Idempotently upload file objects, leaving manifests until last."""
    validate_bucket(bucket)
    stats = {"uploaded": 0, "verified": 0, "missing": 0}
    for row in sorted(rows, key=lambda r: (r["category"], r["version"], r["is_manifest"], r["key"])):
        head = remote_object(client, bucket, row["key"])
        if head is not None:
            verify_remote_head(head, row)
            stats["verified"] += 1
            continue
        if verify_only:
            stats["missing"] += 1
            continue
        # Catch files edited after collect() but before their upload.
        path = Path(row["path"])
        if sha256_file(path) != row["sha256"] or path.stat().st_size != row["size_bytes"]:
            raise ValueError(f"Local file changed after planning: {path}")
        client.upload_file(str(path), bucket, row["key"],
                           ExtraArgs={"Metadata": {"sha256": row["sha256"]}})
        new_head = remote_object(client, bucket, row["key"])
        if new_head is None:
            raise RuntimeError(f"Uploaded object missing: {row['key']}")
        verify_remote_head(new_head, row)
        stats["uploaded"] += 1
    return stats


def create_client() -> Any:
    from src.common.minio_client import create_minio_client
    return create_minio_client()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true", help="Upload missing objects")
    mode.add_argument("--verify", action="store_true", help="HEAD-check remote objects without writing")
    parser.add_argument("--bucket", default="p2-dataset", help="An existing p2-* MinIO bucket")
    parser.add_argument("--category", action="append", choices=sorted(SOURCES),
                        help="Select a category (repeatable); default: all")
    parser.add_argument("--plan-file", type=Path, help="Optional JSON plan output path")
    args = parser.parse_args(argv)
    validate_bucket(args.bucket)
    rows = collect(categories=set(args.category) if args.category else None)
    if not rows:
        parser.error("No versioned P2 artifacts found. Run Tasks 02-09 in this repository first.")
    summary = {"bucket": args.bucket,
               "files": len(rows),
               "versions": len({(r["category"], r["version"]) for r in rows}),
               "size_bytes": sum(r["size_bytes"] for r in rows),
               "categories": sorted({r["category"] for r in rows})}
    print(json.dumps({"plan": summary}, indent=2, ensure_ascii=False))
    if args.plan_file:
        args.plan_file.parent.mkdir(parents=True, exist_ok=True)
        args.plan_file.write_text(json.dumps({"summary": summary, "files": [
            {k: v for k, v in row.items() if k != "path"} for row in rows
        ]}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not args.publish and not args.verify:
        print("DRY RUN: no connection to MinIO; no files uploaded.")
        return 0
    client = create_client()
    client.head_bucket(Bucket=args.bucket)  # Buckets must be created explicitly by the user.
    stats = publish(client, args.bucket, rows, verify_only=args.verify)
    print(json.dumps({"publication": stats}, indent=2))
    return 1 if stats["missing"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
