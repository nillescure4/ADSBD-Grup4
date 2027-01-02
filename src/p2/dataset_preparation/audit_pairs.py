"""Task 06: reproducible blind audit sample and human annotation store.

CLI:
    python -m src.p2.dataset_preparation.audit_pairs prepare
    python -m src.p2.dataset_preparation.audit_pairs status
    python -m src.p2.dataset_preparation.audit_pairs export --reviewer reviewer1

No model loading, positive-pair labels from RAWG, or writes to P1/MinIO.
A teacher-conditioned TEST sample is diagnostic, NEVER independent test ground truth.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sqlite3
import sys
from typing import Any

from src.p2.dataset_preparation import split_corpus as splitlib

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASE = PROJECT_ROOT / "data/p2/dataset_preparation"
CANDIDATES_ROOT = BASE / "candidates"
SPLITS_ROOT = BASE / "splits"
FRAGMENTS_ROOT = BASE / "fragments"
AUDITS_ROOT = BASE / "audits"
ANNOTATIONS_ROOT = BASE / "audit_annotations"
EXPORTS_ROOT = BASE / "audit_exports"
SPLITS = ("train", "validation", "test")
LABELS = ("valid", "partial", "invalid", "unreviewable")
BANDS = ("low", "medium", "high")
VERSION_PATTERN = re.compile(r"audit-v1-[0-9a-f]{16}\Z")
REVIEWER_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,32}\Z")
SHA_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
QUOTAS = {"train": 0.6, "validation": 0.3, "test": 0.1}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(data: Any) -> bytes:
    return splitlib.canonical_json(data)


def jsonl(rows: list[dict[str, Any]]) -> bytes:
    return splitlib.jsonl(rows)


def resolve_version(directory: Path | None, root: Path, pattern: str, kind: str) -> Path:
    if directory is not None:
        folder = directory.resolve()
    else:
        folders = sorted(x for x in root.glob(pattern) if (x / "manifest.json").is_file())
        if len(folders) != 1:
            raise ValueError(f"Expected exactly one {kind} under {root}; found {len(folders)}. "
                             f"Pass --{kind}-dir explicitly.")
        folder = folders[0]
    if not (folder / "manifest.json").is_file():
        raise FileNotFoundError(f"Missing {kind} manifest: {folder}")
    return folder


def verify_version(folder: Path, kind: str, key: str, required: set[str]) -> tuple[dict, dict[str, bytes], str]:
    manifest_bytes = (folder / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if (manifest.get("schema_version") != 1 or manifest.get(key) != folder.name
        or not folder.name.startswith(kind + "-v1-")):
        raise ValueError(f"Unexpected {kind} version manifest")
    entries = manifest.get("files")
    if not isinstance(entries, dict) or not required.issubset(entries):
        raise ValueError(f"Missing {kind} files")
    loaded = {}
    for name, spec in entries.items():
        if (not isinstance(name, str) or Path(name).name != name or name == "manifest.json"
            or not isinstance(spec, dict)):
            raise ValueError(f"Unsafe {kind} filename: {name!r}")
        body = (folder / name).read_bytes()
        if spec.get("bytes") != len(body) or spec.get("sha256") != sha256(body):
            raise ValueError(f"Changed {kind} source: {name}")
        loaded[name] = body
    return manifest, loaded, sha256(manifest_bytes)


def load_source_candidates(candidate_dir: Path, split_dir: Path, fragment_dir: Path
                           ) -> tuple[dict[str, list[dict]], dict[str, str]]:
    required_c = {f"{s}_candidates.jsonl" for s in SPLITS} | {
        f"{s}_capped_candidates.jsonl" for s in SPLITS} | {"summary.json"}
    cm, cb, c_sha = verify_version(candidate_dir, "candidates", "candidate_id", required_c)
    sm, sb, s_sha = verify_version(split_dir, "split", "split_id", {
        f"{s}_images.jsonl" for s in SPLITS} | {"summary.json"})
    fm, fb, f_sha = verify_version(fragment_dir, "fragments", "fragments_id", {
        f"{s}_fragments.jsonl" for s in SPLITS} | {"summary.json"})
    cs = json.loads(cb["summary.json"])
    if (cm.get("source_split_id") != split_dir.name
        or cm.get("source_fragments_id") != fragment_dir.name
        or fm.get("source_split_id") != split_dir.name
        or cs.get("sources", {}).get("split_manifest_sha256") != s_sha
        or cs.get("sources", {}).get("fragments_manifest_sha256") != f_sha
        or cm.get("human_verified_positive_pairs") != 0):
        raise ValueError("Task 05 source versions are not consistent with Task 03/04")
    result = {}
    all_pairs = set()
    for split in SPLITS:
        images = {r["image_id"]: r for r in splitlib.load_jsonl(
            sb[f"{split}_images.jsonl"], f"{split}_images.jsonl")}
        fragments = {r["fragment_id"]: r for r in splitlib.load_jsonl(
            fb[f"{split}_fragments.jsonl"], f"{split}_fragments.jsonl")}
        source_candidates = splitlib.load_jsonl(cb[f"{split}_candidates.jsonl"], f"{split}_candidates.jsonl")
        capped_candidates = splitlib.load_jsonl(
            cb[f"{split}_capped_candidates.jsonl"], f"{split}_capped_candidates.jsonl")
        cap_keys = {(r["image_id"], r["fragment_id"]) for r in capped_candidates}
        keys = {(r["image_id"], r["fragment_id"]) for r in source_candidates}
        if len(keys) != len(source_candidates) or not cap_keys.issubset(keys) or len(cap_keys) != len(capped_candidates):
            raise ValueError(f"Repeated or unknown capped candidate in {split}")
        if (len(source_candidates) != cs["splits"][split]["topk_candidates"]
            or len(capped_candidates) != cs["splits"][split]["capped_candidates"]):
            raise ValueError(f"Candidate summary disagrees with {split} records")
        rows = []
        for item in source_candidates:
            image = images.get(item.get("image_id"))
            frag = fragments.get(item.get("fragment_id"))
            score = item.get("cosine_similarity")
            key = (item.get("image_id"), item.get("fragment_id"))
            if (image is None or frag is None or frag.get("eligible_for_pair_mining") is not True
                or item.get("split") != split or frag.get("split") != split
                or item.get("text") != frag.get("text")
                or item.get("fragment_text_id") != frag.get("text_id")
                or not isinstance(score, (int, float)) or not math.isfinite(score) or abs(score) > 1.001
                or type(item.get("image_to_text_rank")) is not int
                or not 1 <= item["image_to_text_rank"] <= 5
                or type(item.get("mutual_topk")) is not bool
                or image.get("trusted_object_key") != item["image_id"]
                or not SHA_PATTERN.fullmatch(str(image.get("trusted_object_sha256")))
                or not image.get("trusted_bucket")
                or not isinstance(image.get("group_id"), str)
                or not image.get("eligible_for_grouped_split")
                or key in all_pairs):
                raise ValueError(f"Invalid candidate or source reference in {split}: {key}")
            all_pairs.add(key)
            rows.append({**item,
                "audit_pair_id": "pair:" + sha256(f"{split}|{key[0]}|{key[1]}".encode())[:24],
                "image_bucket": image["trusted_bucket"],
                "image_key": image["trusted_object_key"],
                "image_sha256": image["trusted_object_sha256"],
                "image_group": image["group_id"],  # diversity only; hidden in blind UI
                "in_capped_selection": key in cap_keys,
                "teacher_conditioned": True,
            })
        result[split] = sorted(rows, key=lambda x: (x["image_id"], x["image_to_text_rank"]))
    return result, {
        "candidate_id": candidate_dir.name, "candidate_manifest_sha256": c_sha,
        "split_id": split_dir.name, "split_manifest_sha256": s_sha,
        "fragments_id": fragment_dir.name, "fragments_manifest_sha256": f_sha,
    }


def split_allocations(size: int) -> dict[str, int]:
    if size < 12:
        raise ValueError("Sample size must be at least 12")
    raw = {name: size * weight for name, weight in QUOTAS.items()}
    answer = {name: int(raw[name]) for name in SPLITS}
    remainder = size - sum(answer.values())
    for name in sorted(SPLITS, key=lambda x: (-(raw[x] - answer[x]), SPLITS.index(x)))[:remainder]:
        answer[name] += 1
    return answer


def quantiles(rows: list[dict]) -> tuple[float, float]:
    values = sorted(float(r["cosine_similarity"]) for r in rows)
    if not values:
        raise ValueError("No candidate scores available")
    return values[(len(values) - 1) // 3], values[(2 * (len(values) - 1)) // 3]


def score_band(score: float, thresholds: tuple[float, float]) -> str:
    return "low" if score <= thresholds[0] else "medium" if score <= thresholds[1] else "high"


def sample_split(rows: list[dict], count: int, seed: int) -> tuple[list[dict], dict]:
    """Distribute review work across score x reciprocity x cap; one game per sample if possible.

    This is deliberately stratified, NOT an unbiased estimate of full-pool accuracy.
    """
    if count > len(rows):
        raise ValueError(f"Requested {count} samples from only {len(rows)} candidates")
    thresholds = quantiles(rows)
    rng = random.Random(seed)
    cells = [(band, mutual, capped) for band in BANDS for mutual in (False, True)
             for capped in (False, True)]
    grouped = {cell: [] for cell in cells}
    for row in rows:
        cell = (score_band(row["cosine_similarity"], thresholds),
                row["mutual_topk"], row["in_capped_selection"])
        grouped[cell].append({**row, "score_band": cell[0]})
    for cell in cells:
        grouped[cell].sort(key=lambda row: row["audit_pair_id"])
        rng.shuffle(grouped[cell])
    targets = {cell: count // len(cells) + (index < count % len(cells))
               for index, cell in enumerate(cells)}
    chosen = []
    seen_pairs, seen_images, seen_games = set(), set(), set()

    def take(cell: tuple, *, distinct_games: bool) -> bool:
        for row in grouped[cell]:
            if row["audit_pair_id"] in seen_pairs or row["image_id"] in seen_images:
                continue
            if distinct_games and row["image_group"] in seen_games:
                continue
            chosen.append(row)
            seen_pairs.add(row["audit_pair_id"])
            seen_images.add(row["image_id"])
            seen_games.add(row["image_group"])
            return True
        return False

    for cell in cells:
        for _ in range(targets[cell]):
            if not take(cell, distinct_games=True):
                break
    # Fill shortages from all cells, preserving as much stratification as possible.
    while len(chosen) < count:
        advanced = False
        for cell in sorted(cells, key=lambda c: (sum((r["score_band"], r["mutual_topk"],
                  r["in_capped_selection"]) == c for r in chosen), cells.index(c))):
            if take(cell, distinct_games=True):
                advanced = True
                if len(chosen) == count:
                    break
        if not advanced:
            break
    # If there are too few different games, still avoid the same IMAGE.
    while len(chosen) < count:
        advanced = False
        for cell in cells:
            if take(cell, distinct_games=False):
                advanced = True
                if len(chosen) == count:
                    break
        if not advanced:
            break
    if len(chosen) != count:
        raise ValueError(f"Only {len(chosen)} distinct images can be sampled; requested {count}")
    chosen.sort(key=lambda r: (BANDS.index(r["score_band"]), r["mutual_topk"],
                              r["in_capped_selection"], r["audit_pair_id"]))
    return chosen, {"low_cut": thresholds[0], "high_cut": thresholds[1],
                    "sample_strata": {"|".join(map(str, cell)): sum(
                        (r["score_band"], r["mutual_topk"], r["in_capped_selection"]) == cell
                        for r in chosen) for cell in cells}}


def build_sample(candidates: dict[str, list[dict]], source: dict[str, str],
                 *, size: int = 120, seed: int = 42) -> tuple[str, dict[str, bytes], dict]:
    quotas = split_allocations(size)
    sampled = []
    diagnostics = {}
    for index, name in enumerate(SPLITS):
        picked, extra = sample_split(candidates[name], quotas[name], seed + 997 * index)
        sampled.extend(picked)
        diagnostics[name] = {"requested": quotas[name], "selected": len(picked),
                             "distinct_images": len({r["image_id"] for r in picked}),
                             "distinct_games": len({r["image_group"] for r in picked}),
                             **extra}
    # Shuffle review order, to avoid score/split progression bias.
    random.Random(seed + 5003).shuffle(sampled)
    for index, row in enumerate(sampled, 1):
        row["review_order"] = index
        row["audit_role"] = "teacher_diagnostic_only" if row["split"] == "test" else "calibration_audit"
    sample_bytes = jsonl(sampled)
    summary = {
        "schema_version": 1, "source": source, "seed": seed, "sample_size": len(sampled),
        "quotas": quotas, "per_split": diagnostics,
        "policy": {
            "sampling": "score-tertile x reciprocal x capped stratification; unique games preferred",
            "blind_review": "hide teacher scores, game IDs and candidate ranks until after a label",
            "labels": list(LABELS),
            "partial_is_automatic_positive": False,
            "test_is_independent_ground_truth": False,
            "test_audit_role": "teacher-conditioned diagnosis only",
            "human_review_required": True,
            "sampled_valid_rate_is_unbiased_population_precision": False,
        },
    }
    files = {"audit_sample.jsonl": sample_bytes, "summary.json": canonical_json(summary)}
    identity = {"schema_version": 1, "source": source, "seed": seed,
                "sample_size": size, "files": {name: sha256(value) for name, value in sorted(files.items())}}
    audit_id = f"audit-v1-{sha256(canonical_json(identity))[:16]}"
    manifest = {"schema_version": 1, "audit_id": audit_id, "source": source,
                "immutable": True, "human_labels": 0,
                "files": {name: {"bytes": len(value), "sha256": sha256(value)}
                          for name, value in files.items()}}
    files["manifest.json"] = canonical_json(manifest)
    return audit_id, files, summary


def write_sample(root: Path, audit_id: str, files: dict[str, bytes]) -> Path:
    folder = root / audit_id
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("audit_sample.jsonl", "summary.json", "manifest.json"):
        dst = folder / name
        if dst.exists() and dst.read_bytes() != files[name]:
            raise ValueError(f"Immutable audit sample differs: {dst}")
        if not dst.exists():
            atomic_write(dst, files[name])
    return folder


def atomic_write(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        temp.write_bytes(body)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_sample(folder: Path) -> tuple[list[dict], dict, str]:
    if not VERSION_PATTERN.fullmatch(folder.name):
        raise ValueError(f"Invalid audit version folder: {folder}")
    manifest, files, manifest_sha = verify_version(
        folder, "audit", "audit_id", {"audit_sample.jsonl", "summary.json"})
    rows = splitlib.load_jsonl(files["audit_sample.jsonl"], "audit_sample.jsonl")
    summary = json.loads(files["summary.json"])
    if (len(rows) != summary["sample_size"]
        or len({r["audit_pair_id"] for r in rows}) != len(rows)
        or any(r.get("audit_role") != ("teacher_diagnostic_only" if r.get("split") == "test"
                    else "calibration_audit") for r in rows)
        or set(r["split"] for r in rows) - set(SPLITS)
        or len(rows) != sum(summary["quotas"].values())):
        raise ValueError("Invalid, duplicate or corrupted audit sample rows")
    return rows, summary, manifest_sha


def annotation_db_path(audit_id: str, annotation_root: Path = ANNOTATIONS_ROOT) -> Path:
    if not VERSION_PATTERN.fullmatch(audit_id):
        raise ValueError("Invalid audit ID")
    return annotation_root / f"{audit_id}.sqlite3"


def check_reviewer(reviewer: str) -> str:
    if not REVIEWER_PATTERN.fullmatch(reviewer):
        raise ValueError("Reviewer must have 1–32 letters, digits, underscores or hyphens")
    return reviewer


def initialize_annotations(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path, timeout=30) as conn:
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("""CREATE TABLE IF NOT EXISTS annotations (
            audit_pair_id TEXT NOT NULL,
            reviewer TEXT NOT NULL,
            label TEXT NOT NULL CHECK (label IN ('valid','partial','invalid','unreviewable')),
            notes TEXT NOT NULL DEFAULT '',
            audit_manifest_sha256 TEXT NOT NULL,
            created_utc TEXT NOT NULL,
            updated_utc TEXT NOT NULL,
            PRIMARY KEY (audit_pair_id, reviewer)
        )""")


def save_annotation(db_path: Path, rows: list[dict], manifest_sha: str,
                    *, pair_id: str, reviewer: str, label: str, notes: str = "") -> None:
    check_reviewer(reviewer)
    if label not in LABELS:
        raise ValueError(f"Invalid audit label: {label}")
    if not isinstance(notes, str) or len(notes) > 1500:
        raise ValueError("Annotation notes exceed 1500 characters")
    if pair_id not in {r["audit_pair_id"] for r in rows}:
        raise ValueError("Annotation does not belong to this audit sample")
    if not SHA_PATTERN.fullmatch(manifest_sha):
        raise ValueError("Missing audit manifest hash")
    initialize_annotations(db_path)
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path, timeout=30) as conn:
        conn.execute("""INSERT INTO annotations (
            audit_pair_id, reviewer, label, notes, audit_manifest_sha256,
            created_utc, updated_utc) VALUES (?,?,?,?,?,?,?)
            ON CONFLICT(audit_pair_id,reviewer) DO UPDATE SET
                label=excluded.label, notes=excluded.notes,
                updated_utc=excluded.updated_utc
            WHERE audit_manifest_sha256=excluded.audit_manifest_sha256""",
            (pair_id, reviewer, label, notes, manifest_sha, now, now))
        if conn.execute("SELECT changes()").fetchone()[0] != 1:
            raise ValueError("Stored annotation belongs to a different source manifest")


def read_annotations(db_path: Path, reviewer: str, manifest_sha: str) -> dict[str, dict]:
    check_reviewer(reviewer)
    if not db_path.is_file():
        return {}
    with sqlite3.connect(db_path, timeout=30) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""SELECT * FROM annotations WHERE reviewer=?""", (reviewer,)).fetchall()
    if any(r["audit_manifest_sha256"] != manifest_sha for r in rows):
        raise ValueError("Annotation DB references an incompatible audit manifest")
    return {r["audit_pair_id"]: dict(r) for r in rows}


def export_report(audit_dir: Path, reviewer: str, *, annotation_root: Path = ANNOTATIONS_ROOT,
                  output_root: Path = EXPORTS_ROOT) -> tuple[Path, dict]:
    rows, summary, manifest_sha = read_sample(audit_dir)
    annotations = read_annotations(annotation_db_path(audit_dir.name, annotation_root), reviewer, manifest_sha)
    id_rows = {r["audit_pair_id"]: r for r in rows}
    if set(annotations) - set(id_rows):
        raise ValueError("Annotation store contains records outside this sample")
    records = []
    for pair_id, a in sorted(annotations.items()):
        row = id_rows[pair_id]
        records.append({"audit_pair_id": pair_id, "reviewer": reviewer,
                        "label": a["label"], "notes": a["notes"],
                        "updated_utc": a["updated_utc"], "split": row["split"],
                        "audit_role": row["audit_role"],
                        "image_id": row["image_id"], "fragment_id": row["fragment_id"],
                        "cosine_similarity": row["cosine_similarity"],
                        "score_band": row["score_band"], "mutual_topk": row["mutual_topk"],
                        "in_capped_selection": row["in_capped_selection"],
                        "image_to_text_rank": row["image_to_text_rank"]})
    groups = defaultdict(Counter)
    for r in records:
        for key in ("all", f"split:{r['split']}", f"band:{r['score_band']}",
                    f"mutual:{r['mutual_topk']}", f"capped:{r['in_capped_selection']}",
                    f"rank:{r['image_to_text_rank']}"):
            groups[key][r["label"]] += 1
    diagnostics = {}
    for name, counts in sorted(groups.items()):
        determinate = sum(counts[label] for label in ("valid", "partial", "invalid"))
        diagnostics[name] = {"labels": dict(counts), "rated_count": determinate,
                             "valid_fraction_of_rated": round(counts["valid"] / determinate, 4)
                             if determinate else None}
    output = {
        "schema_version": 1, "audit_id": audit_dir.name,
        "audit_manifest_sha256": manifest_sha, "reviewer": reviewer,
        "total_sampled": len(rows), "total_labeled": len(records),
        "remaining": len(rows) - len(records), "by_group": diagnostics,
        "policy": {
            "partial_counted_as_valid": False,
            "test_teacher_candidates_not_independent_ground_truth": True,
            "stratified_sample_unweighted_fractions_not_population_precision": True,
            "threshold_automatically_selected": False,
            "positive_pairs_automatically_published": False,
        },
    }
    folder = output_root / audit_dir.name / reviewer
    atomic_write(folder / "labels.jsonl", jsonl(records))
    atomic_write(folder / "summary.json", canonical_json(output))
    return folder, output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prepare = subs.add_parser("prepare", help="Create immutable stratified teacher-candidate sample")
    prepare.add_argument("--candidates-dir", type=Path)
    prepare.add_argument("--split-dir", type=Path)
    prepare.add_argument("--fragments-dir", type=Path)
    prepare.add_argument("--output-root", type=Path, default=AUDITS_ROOT)
    prepare.add_argument("--sample-size", type=int, default=120)
    prepare.add_argument("--seed", type=int, default=42)
    for cmd in ("status", "export"):
        p = subs.add_parser(cmd)
        p.add_argument("--audit-dir", type=Path)
        p.add_argument("--reviewer", default="reviewer1")
        p.add_argument("--annotations-root", type=Path, default=ANNOTATIONS_ROOT)
        if cmd == "export":
            p.add_argument("--output-root", type=Path, default=EXPORTS_ROOT)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            cdir = resolve_version(args.candidates_dir, CANDIDATES_ROOT, "candidates-v1-*", "candidates")
            sdir = resolve_version(args.split_dir, SPLITS_ROOT, "split-v1-*", "split")
            fdir = resolve_version(args.fragments_dir, FRAGMENTS_ROOT, "fragments-v1-*", "fragments")
            candidates, provenance = load_source_candidates(cdir, sdir, fdir)
            audit_id, files, summary = build_sample(candidates, provenance,
                                                     size=args.sample_size, seed=args.seed)
            folder = write_sample(args.output_root, audit_id, files)
            print("P2 Task 06 candidate audit SAMPLE prepared (no labels yet).")
            print("Audit folder:", folder)
            print("Split quotas:", summary["quotas"])
            print("Launch: python -m streamlit run src/p2/audit_app.py --server.port 8502")
        else:
            folder = resolve_version(args.audit_dir, AUDITS_ROOT, "audit-v1-*", "audit")
            if args.command == "export":
                output, report = export_report(folder, args.reviewer,
                                               annotation_root=args.annotations_root,
                                               output_root=args.output_root)
                print("Export:", output)
                print(json.dumps({"total_labeled": report["total_labeled"],
                                  "remaining": report["remaining"]}, indent=2))
            else:
                sample, _, digest = read_sample(folder)
                annotations = read_annotations(annotation_db_path(folder.name, args.annotations_root),
                                               args.reviewer, digest)
                print(f"{args.reviewer}: {len(annotations)}/{len(sample)} labeled")
    except Exception as exc:
        print(f"[ERROR] P2 Task 06: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
