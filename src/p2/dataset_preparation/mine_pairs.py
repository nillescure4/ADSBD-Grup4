"""Task 05: Jina fragment embeddings and split-isolated semantic candidate mining.

Uses the pinned P1 Jina CLIP v2 encoder for exact Task 04 text fragments,
reuses the existing P1 image vectors (read-only), and never uses game IDs
or RAWG pairing metadata to decide candidate matches.

This produces teacher-ranked CANDIDATES only, not verified positives or test labels.
CPU inference may be substantial for thousands of fragments. Every embedding
batch is verified and checkpointed so reruns resume without recomputing it.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

from src.p2.dataset_preparation import chunk_texts as fragmentlib
from src.p2.dataset_preparation import split_corpus as splitlib
from src.exploitation.jina_clip import (
    CODE_REVISION, DIMENSION, MODEL_ID, MODEL_REVISION,
    TEXT_CODE_REVISION, TEXT_CONFIG_REVISION,
)

SCHEMA_VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FRAGMENTS_ROOT = PROJECT_ROOT / "data/p2/dataset_preparation/fragments"
DEFAULT_SPLITS_ROOT = PROJECT_ROOT / "data/p2/dataset_preparation/splits"
DEFAULT_CACHE_ROOT = PROJECT_ROOT / "data/p2/dataset_preparation/mining_cache"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data/p2/dataset_preparation/candidates"
SPLITS = ("train", "validation", "test")
FRAGMENTS_RE = re.compile(r"fragments-v1-[0-9a-f]{16}\Z")
SPLIT_RE = re.compile(r"split-v1-[0-9a-f]{16}\Z")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(data: Any) -> bytes:
    return splitlib.canonical_json(data)


def jsonl(rows: list[dict[str, Any]]) -> bytes:
    return splitlib.jsonl(rows)


def select_version(explicit: Path | None, root: Path, pattern: str, kind: str) -> Path:
    if explicit is not None:
        folder = explicit.resolve()
    else:
        options = [p for p in root.glob(pattern) if p.is_dir() and (p / "manifest.json").is_file()]
        if len(options) != 1:
            raise ValueError(f"Expected exactly one {kind} in {root}; found {len(options)}. "
                             f"Pass --{kind}-dir explicitly.")
        folder = options[0]
    if not (folder / "manifest.json").is_file():
        raise FileNotFoundError(f"Missing {kind} manifest: {folder}")
    return folder


def verify_files(folder: Path, identifier: str, field: str, pattern: re.Pattern,
                 expected_files: set[str]) -> tuple[dict[str, Any], dict[str, bytes], str]:
    raw = (folder / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if (manifest.get("schema_version") != 1 or manifest.get(field) != identifier
        or identifier != folder.name or not pattern.fullmatch(identifier)
        or manifest.get("positive_pairs") != 0):
        raise ValueError(f"Invalid or incompatible {field} manifest")
    specs = manifest.get("files")
    if not isinstance(specs, dict) or not expected_files.issubset(specs):
        raise ValueError(f"Missing required files in {field} manifest")
    loaded = {}
    for name, spec in specs.items():
        if (not isinstance(name, str) or Path(name).name != name or name == "manifest.json"
            or not isinstance(spec, dict)):
            raise ValueError(f"Unsafe {field} artifact entry: {name!r}")
        body = (folder / name).read_bytes()
        if len(body) != spec.get("bytes") or sha256(body) != spec.get("sha256"):
            raise ValueError(f"Corrupt or modified {field} artifact: {name}")
        loaded[name] = body
    return manifest, loaded, sha256(raw)


def load_sources(fragment_dir: Path, split_dir: Path) -> tuple[
    dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], dict[str, str]
]:
    f_manifest, f_files, f_sha = verify_files(
        fragment_dir, fragment_dir.name, "fragments_id", FRAGMENTS_RE,
        {f"{name}_fragments.jsonl" for name in SPLITS} | {"summary.json"},
    )
    s_manifest, s_files, s_sha = verify_files(
        split_dir, split_dir.name, "split_id", SPLIT_RE,
        {f"{name}_images.jsonl" for name in SPLITS} | {f"{name}_texts.jsonl" for name in SPLITS}
        | {"summary.json", "group_assignments.jsonl"},
    )
    if (f_manifest.get("source_split_id") != split_dir.name
        or f_manifest.get("source_split_manifest_sha256") != s_sha):
        raise ValueError("Task 04 fragments do not originate from the selected Task 03 split")
    fragments = {}
    images = {}
    global_fragment_ids = set()
    global_image_ids = set()
    for name in SPLITS:
        fr = splitlib.load_jsonl(f_files[f"{name}_fragments.jsonl"], f"{name}_fragments.jsonl")
        im = splitlib.load_jsonl(s_files[f"{name}_images.jsonl"], f"{name}_images.jsonl")
        source_texts = {
            row["text_id"]: row for row in splitlib.load_jsonl(
                s_files[f"{name}_texts.jsonl"], f"{name}_texts.jsonl")
        }
        for row in fr:
            fragment_id = row.get("fragment_id")
            value = row.get("text")
            original = source_texts.get(row.get("text_id"), {}).get("description_clean")
            start, end = row.get("start_char"), row.get("end_char")
            if (not isinstance(fragment_id, str) or fragment_id in global_fragment_ids
                or row.get("split") != name or not isinstance(value, str) or not value
                or not isinstance(start, int) or not isinstance(end, int)
                or not isinstance(original, str) or original[start:end] != value
                or not (0 <= start < end <= len(original))
                or row.get("fragment_sha256") != sha256(value.encode("utf-8"))
                or type(row.get("eligible_for_pair_mining")) is not bool):
                raise ValueError(f"Invalid fragment or source text: {fragment_id}")
            global_fragment_ids.add(fragment_id)
        for row in im:
            image_id = row.get("image_id")
            if (not isinstance(image_id, str) or image_id in global_image_ids
                or row.get("trusted_object_key") != image_id
                or type(row.get("game_id")) is not int
                or not row.get("eligible_for_grouped_split")):
                raise ValueError(f"Invalid or duplicate Task 03 image: {image_id}")
            global_image_ids.add(image_id)
        fragments[name] = sorted((row for row in fr if row["eligible_for_pair_mining"]),
                                 key=lambda row: row["fragment_id"])
        images[name] = sorted(im, key=lambda row: row["image_id"])
        f_summary = json.loads(f_files["summary.json"])
        if (len(fr) != f_summary["splits"][name]["fragments"]
            or len(fragments[name]) != f_summary["splits"][name]["eligible_for_pair_mining"]):
            raise ValueError(f"Task 04 summary disagrees with fragments in {name}")
    if len(global_image_ids) != sum(json.loads(s_files["summary.json"])["splits"][n]["images"] for n in SPLITS):
        raise ValueError("Task 03 image counts do not match split files")
    provenance = {
        "fragments_id": fragment_dir.name,
        "fragments_manifest_sha256": f_sha,
        "split_id": split_dir.name,
        "split_manifest_sha256": s_sha,
        "student_tokenizer": f_manifest.get("tokenizer", {}),
    }
    return fragments, images, provenance


def validate_vectors(matrix: np.ndarray, *, dimension: int = DIMENSION) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != dimension or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid Jina embeddings: expected shape [N, {dimension}], all finite")
    if len(matrix):
        norm = np.linalg.norm(matrix, axis=1)
        if not np.all(np.abs(norm - 1.0) <= 0.002):
            raise ValueError("Embeddings are not L2-normalized")
    return matrix


def load_image_vectors(db_path: Path, images: dict[str, list[dict[str, Any]]],
                       collection_name: str = "images_jina_clip_v2", page_size: int = 256,
                       collection: Any = None) -> tuple[dict[str, np.ndarray], str]:
    """Fetch only existing P1 vectors; no image inference and no Chroma writes."""
    expected = {row["image_id"]: row for name in SPLITS for row in images[name]}
    if collection is None:
        import chromadb
        from src.common.chroma_reads import ReliableReads
        collection = ReliableReads(chromadb.PersistentClient(path=str(db_path)).get_collection(
            name=collection_name, embedding_function=None))
    if collection.count() != len(expected):
        raise ValueError(f"Expected {len(expected)} image vectors, Chroma has {collection.count()}; "
                         "reconcile the P1 index before mining")
    found = {}
    for offset in range(0, collection.count(), page_size):
        result = collection.get(offset=offset, limit=page_size, include=["metadatas", "embeddings"])
        ids = result.get("ids", [])
        metas = result.get("metadatas", [])
        vectors = result.get("embeddings")
        if vectors is None or len(ids) != len(metas) or len(ids) != len(vectors):
            raise ValueError("Incomplete Chroma image batch")
        matrix = validate_vectors(np.asarray(vectors, dtype=np.float32))
        for index, record_id in enumerate(ids):
            metadata = metas[index] or {}
            key = metadata.get("trusted_object_key")
            source = expected.get(key)
            if (source is None or key in found or metadata.get("asset_id") != key
                or metadata.get("trusted_object_sha256") != source.get("trusted_object_sha256")
                or metadata.get("model_id") != MODEL_ID
                or metadata.get("model_revision") != MODEL_REVISION
                or metadata.get("dimension") != DIMENSION
                or metadata.get("normalization") != "L2"):
                raise ValueError(f"Unexpected, stale or incompatible Jina image vector: {record_id}")
            found[key] = matrix[index].copy()
    if set(found) != set(expected):
        raise ValueError("Missing or extra Jina image vectors")
    concatenated = np.stack([found[k] for k in sorted(found)], axis=0)
    vector_sha = sha256(concatenated.astype("<f4", copy=False).tobytes())
    return found, vector_sha


def teacher_identity() -> dict[str, Any]:
    return {"model_id": MODEL_ID, "model_revision": MODEL_REVISION,
            "code_revision": CODE_REVISION, "text_config_revision": TEXT_CONFIG_REVISION,
            "text_code_revision": TEXT_CODE_REVISION, "dimension": DIMENSION,
            "document_task": "none", "query_prefix": None, "normalization": "L2",
            "representation": "exact_verbatim_fragment"}


def cache_root_for(cache_root: Path, provenance: dict[str, Any],
                   fragments: dict[str, list[dict[str, Any]]],
                   batch_size: int, device: str) -> tuple[Path, dict[str, Any]]:
    spec = {"schema_version": SCHEMA_VERSION, "sources": provenance,
            "teacher": teacher_identity(), "batch_size": batch_size, "device": device,
            "eligible_content": {name: sha256(canonical_json([
                [row["fragment_id"], row["fragment_sha256"]] for row in fragments[name]
            ])) for name in SPLITS}}
    digest = sha256(canonical_json(spec))[:16]
    return cache_root / f"jina-fragments-v1-{digest}", spec


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_or_embed_fragments(fragments: dict[str, list[dict[str, Any]]],
                            provenance: dict[str, Any], *, cache_root: Path,
                            batch_size: int, device: str,
                            encoder_factory: Any = None) -> tuple[dict[str, np.ndarray], Path, dict[str, int]]:
    if not 1 <= batch_size <= 256:
        raise ValueError("--batch-size must be between 1 and 256")
    folder, spec = cache_root_for(cache_root, provenance, fragments, batch_size, device)
    folder.mkdir(parents=True, exist_ok=True)
    spec_path = folder / "cache_spec.json"
    canonical = canonical_json(spec)
    if spec_path.exists():
        if spec_path.read_bytes() != canonical:
            raise ValueError("Existing embedding cache has incompatible settings")
    else:
        write_atomic(spec_path, canonical)
    all_vectors = {}
    counts = {"computed_batches": 0, "resumed_batches": 0, "encoded_fragments": 0}
    encoder = None
    for name in SPLITS:
        rows = fragments[name]
        collected = []
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset:offset + batch_size]
            key = sha256(canonical_json([[r["fragment_id"], r["fragment_sha256"]] for r in batch]))[:16]
            path = folder / name / f"batch-{offset:06d}-{key}.npz"
            ids = [row["fragment_id"] for row in batch]
            if path.exists():
                try:
                    with np.load(path, allow_pickle=False) as saved:
                        got_ids = saved["ids"].tolist()
                        vectors = validate_vectors(saved["vectors"])
                    if got_ids != ids or len(vectors) != len(batch):
                        raise ValueError("Cache batch has wrong fragment IDs or shape")
                except Exception as exc:
                    raise ValueError(f"Corrupt embedding batch {path}; manual review required: {exc}") from exc
                counts["resumed_batches"] += 1
            else:
                if encoder is None:
                    from src.exploitation.jina_clip import JinaEncoder
                    encoder = encoder_factory(device) if encoder_factory is not None else JinaEncoder(device=device)
                    if encoder.dimension != DIMENSION:
                        raise ValueError("Incompatible teacher encoder dimension")
                texts = [row["text"] for row in batch]
                vectors = validate_vectors(np.asarray(encoder.encode(texts, query=False), dtype=np.float32))
                if len(vectors) != len(batch):
                    raise ValueError("Teacher returned a different number of embeddings")
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_name(path.name + ".tmp")
                try:
                    with temp.open("wb") as handle:
                        np.savez_compressed(handle, ids=np.asarray(ids), vectors=vectors)
                    # Confirm saved data is valid before committing this batch.
                    with np.load(temp, allow_pickle=False) as saved:
                        if saved["ids"].tolist() != ids:
                            raise ValueError("Temporary embedding batch does not match request")
                        validate_vectors(saved["vectors"])
                    os.replace(temp, path)
                finally:
                    temp.unlink(missing_ok=True)
                counts["computed_batches"] += 1
                counts["encoded_fragments"] += len(batch)
                print(f"[EMBED] {name}: {min(offset+batch_size,len(rows))}/{len(rows)} fragments cached", flush=True)
            collected.append(vectors)
        all_vectors[name] = (validate_vectors(np.concatenate(collected, axis=0)) if collected
                             else np.empty((0, DIMENSION), dtype=np.float32))
    return all_vectors, folder, counts


def rank_candidates(image_rows: list[dict[str, Any]], image_matrix: np.ndarray,
                    fragment_rows: list[dict[str, Any]], text_matrix: np.ndarray, *,
                    top_k: int = 5, max_images_per_fragment: int = 3,
                    image_batch_size: int = 128,
                    reverse_top_k: int = 5) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Cosine ranks ONLY, using no game IDs or provenance fields as positive labels."""
    if not (1 <= top_k <= 100 and 1 <= max_images_per_fragment <= 100
            and 1 <= image_batch_size <= 2048 and 1 <= reverse_top_k <= 100):
        raise ValueError("Invalid candidate ranking settings")
    if image_matrix.shape != (len(image_rows), DIMENSION) or text_matrix.shape != (len(fragment_rows), DIMENSION):
        raise ValueError("Candidate matrices have incompatible shapes")
    if not len(image_rows) or not len(fragment_rows):
        return [], []
    # Sorting by ID makes exact score ties deterministic.
    if ([r["image_id"] for r in image_rows] != sorted(r["image_id"] for r in image_rows)
        or [r["fragment_id"] for r in fragment_rows] != sorted(r["fragment_id"] for r in fragment_rows)):
        raise ValueError("Candidate inputs must be sorted by source ID")
    picks = []
    # Accumulate forward top K per image with bounded score matrices.
    for offset in range(0, len(image_rows), image_batch_size):
        scores = image_matrix[offset:offset + image_batch_size] @ text_matrix.T
        for local_index in range(len(scores)):
            score_row = scores[local_index]
            ordering = np.argsort(-score_row, kind="stable")[:top_k]
            margin = float(score_row[ordering[0]] - score_row[ordering[1]]) if len(ordering) >= 2 else None
            for position, text_pos in enumerate(ordering, 1):
                picks.append({
                    "image_id": image_rows[offset + local_index]["image_id"],
                    "fragment_id": fragment_rows[int(text_pos)]["fragment_id"],
                    "image_to_text_rank": position,
                    "cosine_similarity": round(float(score_row[text_pos]), 7),
                    "top1_top2_margin": round(margin, 7) if margin is not None else None,
                    "split": fragment_rows[int(text_pos)]["split"],
                    "text": fragment_rows[int(text_pos)]["text"],
                    "fragment_text_id": fragment_rows[int(text_pos)]["text_id"],
                })
    # Reverse top K image ranking for all candidate fragments, also bounded.
    img_index = {row["image_id"]: i for i, row in enumerate(image_rows)}
    txt_index = {row["fragment_id"]: i for i, row in enumerate(fragment_rows)}
    reverse = {}
    selected_texts = sorted({row["fragment_id"] for row in picks})
    for offset in range(0, len(selected_texts), 64):
        batch_texts = selected_texts[offset:offset + 64]
        positions = [txt_index[t] for t in batch_texts]
        reverse_scores = image_matrix @ text_matrix[positions].T
        indices = np.argsort(-reverse_scores, axis=0, kind="stable")[:reverse_top_k]
        for t, fragment_id in enumerate(batch_texts):
            reverse[fragment_id] = {image_rows[int(i)]["image_id"]: rank
                                    for rank, i in enumerate(indices[:, t], 1)}
    for row in picks:
        row["text_to_image_rank_topk"] = reverse[row["fragment_id"]].get(row["image_id"])
        row["mutual_topk"] = row["text_to_image_rank_topk"] is not None
    # Cap globally, highest similarity first. This is coverage control, NOT validity labeling.
    picks.sort(key=lambda r: (-r["cosine_similarity"], r["image_id"], r["fragment_id"]))
    usage = Counter()
    capped = []
    for row in picks:
        if usage[row["fragment_id"]] < max_images_per_fragment:
            capped.append(dict(row))
            usage[row["fragment_id"]] += 1
    picks.sort(key=lambda r: (r["image_id"], r["image_to_text_rank"]))
    capped.sort(key=lambda r: (r["image_id"], r["image_to_text_rank"]))
    return picks, capped


def assemble_candidate_files(fragments: dict[str, list[dict[str, Any]]],
                             images: dict[str, list[dict[str, Any]]],
                             text_vectors: dict[str, np.ndarray],
                             image_vectors: dict[str, np.ndarray],
                             provenance: dict[str, Any], *, image_vector_sha256: str,
                             cache_folder: Path, top_k: int = 5,
                             max_images_per_fragment: int = 3,
                             image_batch_size: int = 128) -> tuple[str, dict[str, bytes], dict[str, Any]]:
    files = {}
    stats = {}
    for name in SPLITS:
        fr = fragments[name]
        im = images[name]
        im_mat = validate_vectors(np.stack([image_vectors[r["image_id"]] for r in im]) if im else
                                 np.empty((0, DIMENSION), dtype=np.float32))
        txt_mat = validate_vectors(text_vectors[name])
        candidates, capped = rank_candidates(
            im, im_mat, fr, txt_mat, top_k=top_k,
            max_images_per_fragment=max_images_per_fragment,
            image_batch_size=image_batch_size,
        )
        files[f"{name}_candidates.jsonl"] = jsonl(candidates)
        files[f"{name}_capped_candidates.jsonl"] = jsonl(capped)
        stats[name] = {
            "images": len(im), "eligible_fragments": len(fr),
            "topk_candidates": len(candidates), "capped_candidates": len(capped),
            "mutual_topk_candidates": sum(row["mutual_topk"] for row in candidates),
            "images_with_capped_candidate": len({row["image_id"] for row in capped}),
            "distinct_fragments_reused_after_cap": len({row["fragment_id"] for row in capped}),
            "cosine_top1_min": round(min((r["cosine_similarity"] for r in candidates
                                           if r["image_to_text_rank"] == 1), default=0), 5),
            "cosine_top1_max": round(max((r["cosine_similarity"] for r in candidates
                                           if r["image_to_text_rank"] == 1), default=0), 5),
        }
    summary = {
        "schema_version": SCHEMA_VERSION,
        "sources": provenance,
        "teacher": teacher_identity(),
        "image_vector_sha256": image_vector_sha256,
        "embedding_cache_dir": cache_folder.name,
        "splits": stats,
        "policy": {
            "model_output": "teacher cosine similarity (not a probability or positive label)",
            "image_to_text_top_k": top_k,
            "text_to_image_reverse_top_k": 5,
            "max_images_per_text_fragment": max_images_per_fragment,
            "per_split_only": True,
            "game_ids_for_positive_labels": False,
            "existing_image_vectors_reused": True,
            "new_fragment_embeddings_cached": True,
            "automatic_cosine_threshold": None,
            "manual_pair_quality_audit_required": True,
            "test_candidates_are_not_ground_truth": True,
            "semantic_positive_pairs_created": False,
        },
    }
    files["summary.json"] = canonical_json(summary)
    identity = {"schema_version": SCHEMA_VERSION, "sources": provenance,
                "teacher": teacher_identity(), "image_vector_sha256": image_vector_sha256,
                "params": {"top_k": top_k, "cap": max_images_per_fragment,
                           "image_batch_size": image_batch_size},
                "files": {name: sha256(value) for name, value in sorted(files.items())}}
    version_id = f"candidates-v1-{sha256(canonical_json(identity))[:16]}"
    files["manifest.json"] = canonical_json({
        "candidate_id": version_id, "schema_version": SCHEMA_VERSION,
        "source_fragments_id": provenance["fragments_id"],
        "source_split_id": provenance["split_id"],
        "teacher": teacher_identity(),
        "image_vector_sha256": image_vector_sha256,
        "files": {name: {"bytes": len(body), "sha256": sha256(body)}
                  for name, body in sorted(files.items())},
        "immutable": True, "human_verified_positive_pairs": 0,
    })
    return version_id, files, summary


def write_version(output_root: Path, version_id: str, files: dict[str, bytes]) -> Path:
    path = output_root / version_id
    path.mkdir(parents=True, exist_ok=True)
    for name in sorted(x for x in files if x != "manifest.json") + ["manifest.json"]:
        destination = path / name
        if destination.exists():
            if destination.read_bytes() != files[name]:
                raise ValueError(f"Immutable candidate file conflict: {destination}")
        else:
            write_atomic(destination, files[name])
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fragments-dir", type=Path, help="Explicit Task 04 fragments version")
    parser.add_argument("--split-dir", type=Path, help="Explicit Task 03 split version")
    parser.add_argument("--fragments-root", type=Path, default=DEFAULT_FRAGMENTS_ROOT)
    parser.add_argument("--splits-root", type=Path, default=DEFAULT_SPLITS_ROOT)
    parser.add_argument("--chroma-path", type=Path, default=PROJECT_ROOT / "data/exploitation/chroma")
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=8, help="Jina text inference batch size; reruns resume per batch")
    parser.add_argument("--image-batch-size", type=int, default=128, help="Images per cosine-score matrix block")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-images-per-fragment", type=int, default=3)
    parser.add_argument("--check-only", action="store_true", help="Verify input manifests without model inference")
    args = parser.parse_args(argv)
    try:
        fragment_dir = select_version(args.fragments_dir, args.fragments_root,
                                      "fragments-v1-*", "fragments")
        # Derive split version exactly from Task 04; never choose an unrelated one.
        f_manifest = json.loads((fragment_dir / "manifest.json").read_bytes())
        split_dir = select_version(args.split_dir, args.splits_root,
                                   "split-v1-*", "split")
        if f_manifest.get("source_split_id") != split_dir.name:
            raise ValueError("Selected Task 04 fragments and Task 03 split do not match")
        fragments, images, provenance = load_sources(fragment_dir, split_dir)
        print("\n=== P2 TASK 05: SEMANTIC CANDIDATE MINING ===", flush=True)
        for name in SPLITS:
            print(f"{name:12} {len(fragments[name]):5} eligible fragments, "
                  f"{len(images[name]):5} images", flush=True)
        if args.check_only:
            print("Source manifests valid. No model was loaded or output written.")
            return 0
        image_vectors, image_vector_sha = load_image_vectors(args.chroma_path, images)
        text_vectors, cache_folder, counts = read_or_embed_fragments(
            fragments, provenance, cache_root=args.cache_root,
            batch_size=args.batch_size, device=args.device,
        )
        version_id, files, summary = assemble_candidate_files(
            fragments, images, text_vectors, image_vectors, provenance,
            image_vector_sha256=image_vector_sha, cache_folder=cache_folder,
            top_k=args.top_k, max_images_per_fragment=args.max_images_per_fragment,
            image_batch_size=args.image_batch_size,
        )
        folder = write_version(args.output_root, version_id, files)
    except Exception as exc:
        print(f"[ERROR] P2 Task 05: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    for name in SPLITS:
        stat = summary["splits"][name]
        print(f"{name:12} {stat['topk_candidates']:5} top-k candidates, "
              f"{stat['capped_candidates']:5} capped candidates, "
              f"{stat['mutual_topk_candidates']} reciprocal", flush=True)
    print(f"New fragments encoded: {counts['encoded_fragments']}")
    print(f"Cached batches reused: {counts['resumed_batches']}")
    print(f"Embeddings cache: {cache_folder}")
    print(f"Candidates: {folder}")
    print("CANDIDATES ONLY: human audit required. No positive labels or ground-truth test pairs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
