"""Task 07: versioned, conservative weak image-text pairs from Task 05/06.

Produces weak TRAIN pairs, validation PROPOSALS and test TEACHER DIAGNOSTICS.
No test positive ground truth is created; no original game/image association is
used to identify positive pairs. Human partial/invalid judgments veto candidates.

Usage:
    python -m src.p2.dataset_preparation.build_pair_dataset --check-only
    python -m src.p2.dataset_preparation.build_pair_dataset

Reads local immutable Tasks 03-06 and the Task 06 exported annotations.
Does not access MinIO, Chroma, models or modify any Task 01-06 artifact.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

from src.p2.dataset_preparation import audit_pairs as auditlib
from src.p2.dataset_preparation import split_corpus as splitlib

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASE = PROJECT_ROOT / "data/p2/dataset_preparation"
OUTPUT_ROOT = BASE / "paired_datasets"
RULES = ("mutual_rank1", "mutual", "rank1", "mutual_capped")
SPLITS = ("train", "validation", "test")
NON_POSITIVE = frozenset(("partial", "invalid", "unreviewable"))
LABELS = frozenset(("valid", "partial", "invalid", "unreviewable"))
SCHEMA = 1


def sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def canonical_json(data: Any) -> bytes:
    return splitlib.canonical_json(data)


def jsonl(rows: list[dict[str, Any]]) -> bytes:
    return splitlib.jsonl(rows)


def matches_rule(row: dict[str, Any], rule: str) -> bool:
    if rule not in RULES:
        raise ValueError(f"Unknown selection rule: {rule}")
    is_mutual = row["mutual_topk"] is True
    rank1 = row["image_to_text_rank"] == 1
    capped = row["in_capped_selection"] is True
    return {
        "mutual_rank1": is_mutual and rank1,
        "mutual": is_mutual,
        "rank1": rank1,
        "mutual_capped": is_mutual and capped,
    }[rule]


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> list[float] | None:
    """Two-sided Wilson 95% interval, not a population-wide guarantee."""
    if n < 0 or not 0 <= successes <= n:
        raise ValueError("Invalid count for Wilson interval")
    if n == 0:
        return None
    phat = successes / n
    denominator = 1 + z*z/n
    center = (phat + z*z/(2*n)) / denominator
    half = z*math.sqrt(phat*(1-phat)/n + z*z/(4*n*n))/denominator
    return [round(max(0.0, center-half), 4), round(min(1.0, center+half), 4)]


def score_audit(rows: list[dict[str, Any]], rule: str) -> dict[str, Any]:
    selected = [r for r in rows if matches_rule(r, rule)]
    counts = Counter(r["label"] for r in selected)
    rated = sum(counts[label] for label in ("valid", "partial", "invalid"))
    valid = counts["valid"]
    return {
        "sampled_matches": len(selected),
        "rated_matches": rated,
        "valid": valid,
        "partial": counts["partial"],
        "invalid": counts["invalid"],
        "unreviewable": counts["unreviewable"],
        "valid_fraction_of_rated": round(valid/rated, 4) if rated else None,
        "wilson_95pct": wilson_interval(valid, rated),
    }


def verify_annotations(audit_dir: Path, export_dir: Path, sources: dict[str, str],
                       *, require_complete: bool = True
                       ) -> tuple[dict[str, dict[str, Any]], dict[str, Any], str]:
    """Join exported judgments to immutable sample, checking source and identity."""
    sample, sample_summary, audit_sha = auditlib.read_sample(audit_dir)
    manifest_source = sample_summary.get("source", {})
    for key in ("candidate_id", "candidate_manifest_sha256", "split_id",
                "split_manifest_sha256", "fragments_id", "fragments_manifest_sha256"):
        if manifest_source.get(key) != sources.get(key):
            raise ValueError(f"Task 06 audit was prepared from different Task 03-05 inputs: {key}")
    labels_path = export_dir / "labels.jsonl"
    summary_path = export_dir / "summary.json"
    if not labels_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(f"Task 06 exported labels not found under {export_dir}. Run audit_pairs export.")
    raw_labels = labels_path.read_bytes()
    raw_summary = summary_path.read_bytes()
    labels = splitlib.load_jsonl(raw_labels, "labels.jsonl")
    report = json.loads(raw_summary)
    if (report.get("audit_id") != audit_dir.name
        or report.get("audit_manifest_sha256") != audit_sha
        or report.get("total_sampled") != len(sample)
        or report.get("total_labeled") != len(labels)
        or report.get("remaining") != len(sample) - len(labels)
        or not isinstance(report.get("reviewer"), str)
        or not report["reviewer"]):
        raise ValueError("Task 06 export summary is inconsistent with its audit")
    if require_complete and len(labels) != len(sample):
        raise ValueError(f"Incomplete annotation: {len(labels)}/{len(sample)}")
    reference = {r["audit_pair_id"]: r for r in sample}
    if len(reference) != len(sample):
        raise ValueError("Audit sample contains repeated pair IDs")
    seen = set()
    joined: dict[str, dict[str, Any]] = {}
    for row in labels:
        pair_id = row.get("audit_pair_id")
        original = reference.get(pair_id)
        if original is None or pair_id in seen:
            raise ValueError("Unknown or duplicate exported annotation")
        seen.add(pair_id)
        if row.get("label") not in LABELS or row.get("reviewer") != report["reviewer"]:
            raise ValueError("Invalid exported annotation label or reviewer")
        for field in ("split", "audit_role", "image_id", "fragment_id", "mutual_topk",
                      "in_capped_selection", "image_to_text_rank", "score_band"):
            if row.get(field) != original.get(field):
                raise ValueError(f"Annotation does not match audit source: {field}")
        if abs(row.get("cosine_similarity", float("nan")) - original["cosine_similarity"]) > 1e-8:
            raise ValueError("Annotation has changed teacher score")
        if row["split"] == "test" and row["audit_role"] != "teacher_diagnostic_only":
            raise ValueError("Test audit must be diagnostic-only")
        if row["split"] != "test" and row["audit_role"] != "calibration_audit":
            raise ValueError("Non-test audit role mismatch")
        joined[pair_id] = row
    return joined, {
        "audit_id": audit_dir.name,
        "audit_manifest_sha256": audit_sha,
        "reviewer": report["reviewer"],
        "export_labels_sha256": sha256(raw_labels),
        "export_summary_sha256": sha256(raw_summary),
        "labels": len(labels),
        "complete": len(labels) == len(sample),
    }, audit_sha


def audit_diagnostics(labels: dict[str, dict[str, Any]], rule: str) -> dict[str, Any]:
    rows = list(labels.values())
    per_split = {name: [r for r in rows if r["split"] == name] for name in SPLITS}
    return {
        "total_labeled": len(rows),
        "labels": dict(sorted(Counter(r["label"] for r in rows).items())),
        "per_split": {
            name: {
                "all_reviewed": {
                    "valid": sum(r["label"] == "valid" for r in per_split[name]),
                    "partial": sum(r["label"] == "partial" for r in per_split[name]),
                    "invalid": sum(r["label"] == "invalid" for r in per_split[name]),
                    "unreviewable": sum(r["label"] == "unreviewable" for r in per_split[name]),
                    "total": len(per_split[name]),
                },
                "rule_matches": score_audit(per_split[name], rule),
            }
            for name in SPLITS
        },
        "rules_on_train_only": {name: score_audit(per_split["train"], name) for name in RULES},
        "selected_rule_held_out_validation": score_audit(per_split["validation"], rule),
        "test_is_teacher_conditioned_diagnostic_only": True,
        "ratings_are_not_unbiased_population_precision": True,
    }


def choose_rows(rows: list[dict[str, Any]], labels: dict[str, dict[str, Any]],
                rule: str, max_images_per_fragment: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select by semantic teacher signals ONLY; human veto is exclusion only.

    No game ID, matching group, game name or original association is consulted
    for deciding positives. In particular, same-game is neither required nor
    sufficient for selection.
    """
    if max_images_per_fragment < 1:
        raise ValueError("max_images_per_fragment must be >= 1")
    ranking = sorted(rows, key=lambda x: (-x["cosine_similarity"], x["image_id"], x["fragment_id"]))
    chosen = []
    fragment_uses: Counter[str] = Counter()
    image_used = set()
    eligible_by_rule = 0
    human_veto = 0
    capacity_rejections = 0
    image_rejections = 0
    for row in ranking:
        if not matches_rule(row, rule):
            continue
        eligible_by_rule += 1
        human = labels.get(row["audit_pair_id"])
        if human is not None and human["label"] in NON_POSITIVE:
            human_veto += 1
            continue
        if row["image_id"] in image_used:
            image_rejections += 1
            continue
        if fragment_uses[row["fragment_id"]] >= max_images_per_fragment:
            capacity_rejections += 1
            continue
        fragment_uses[row["fragment_id"]] += 1
        image_used.add(row["image_id"])
        chosen.append(row)
    return sorted(chosen, key=lambda r: (r["image_id"], r["fragment_id"])), {
        "passing_teacher_rule": eligible_by_rule,
        "vetoed_by_human_partial_invalid_or_unreviewable": human_veto,
        "removed_due_to_fragment_cap": capacity_rejections,
        "removed_due_to_one_pair_per_image": image_rejections,
        "selected": len(chosen),
        "unique_images": len(image_used),
        "unique_fragments": len(fragment_uses),
    }


def pair_record(row: dict[str, Any], fragment: dict[str, Any], *, split: str,
                human_label: str | None) -> dict[str, Any]:
    if row["split"] != split or fragment["split"] != split or fragment["fragment_id"] != row["fragment_id"]:
        raise ValueError("Cross-split or wrong fragment in candidate selection")
    if row["text"] != fragment["text"] or not fragment["eligible_for_pair_mining"]:
        raise ValueError("Candidate fragment is not eligible or has changed")
    return {
        "pair_id": row["audit_pair_id"],
        "split": split,
        "image_id": row["image_id"],
        "image_bucket": row["image_bucket"],
        "image_key": row["image_key"],
        "image_sha256": row["image_sha256"],
        "image_group_id": row["image_group"],  # audit/leakage tracing ONLY
        "fragment_id": row["fragment_id"],
        "fragment_source_text_id": fragment["text_id"],
        "fragment_source_group_id": fragment["group_id"],  # NOT used to determine a positive
        "fragment_text": fragment["text"],
        "fragment_sha256": fragment["fragment_sha256"],
        "fragment_start_char": fragment["start_char"],
        "fragment_end_char": fragment["end_char"],
        "student_token_count_including_special": fragment["token_count_including_special"],
        "teacher_model": "jinaai/jina-clip-v2",
        "teacher_cosine_similarity": row["cosine_similarity"],
        "teacher_image_to_text_rank": row["image_to_text_rank"],
        "teacher_text_to_image_rank_topk": row["text_to_image_rank_topk"],
        "teacher_mutual_topk": row["mutual_topk"],
        "teacher_in_original_capped_selection": row["in_capped_selection"],
        "human_audit_label_if_sampled": human_label,
        "supervision_status": "weak_teacher_pseudo_positive_not_human_ground_truth" if split == "train"
                              else ("validation_teacher_proposal_not_ground_truth" if split == "validation"
                                    else "test_teacher_diagnostic_not_ground_truth"),
    }


def assemble_dataset(candidates: dict[str, list[dict[str, Any]]],
                     fragments: dict[str, dict[str, dict[str, Any]]],
                     labels: dict[str, dict[str, Any]], sources: dict[str, str],
                     export_source: dict[str, Any], *, rule: str = "mutual_rank1",
                     max_images_per_fragment: int = 3) -> tuple[str, dict[str, bytes], dict[str, Any]]:
    if rule not in RULES:
        raise ValueError(f"Unsupported teacher rule: {rule}")
    files: dict[str, bytes] = {}
    stats = {}
    file_names = {"train": "train_weak_pairs.jsonl",
                  "validation": "validation_teacher_proposals.jsonl",
                  "test": "test_teacher_diagnostics.jsonl"}
    label_split_counts = {name: 0 for name in SPLITS}
    for name in SPLITS:
        rows = candidates[name]
        if any(r["split"] != name for r in rows):
            raise ValueError("Candidate with wrong split")
        selected, info = choose_rows(rows, labels, rule, max_images_per_fragment)
        prepared = []
        for row in selected:
            frag = fragments[name].get(row["fragment_id"])
            if frag is None:
                raise ValueError("Missing eligible fragment referenced by candidate")
            label = labels.get(row["audit_pair_id"], {}).get("label")
            if label == "valid":
                label_split_counts[name] += 1
            prepared.append(pair_record(row, frag, split=name, human_label=label))
        files[file_names[name]] = jsonl(prepared)
        info["total_images"] = len({r["image_id"] for r in rows})
        info["coverage_fraction"] = round(info["unique_images"] / info["total_images"], 4) if info["total_images"] else 0
        stats[name] = info
    for name in SPLITS:
        human_rows = sorted((r for r in labels.values() if r["split"] == name),
                            key=lambda r: r["audit_pair_id"])
        files[f"{name}_reviewed_audit.jsonl"] = jsonl(human_rows)
    report = audit_diagnostics(labels, rule)
    report["selection"] = {"rule": rule, "max_images_per_fragment": max_images_per_fragment,
                           "manual_label_used_to_create_extra_positives": False,
                           "manual_partial_invalid_unreviewable_vetoes": True,
                           "cosine_threshold": None,
                           "reproducibility": "identical sources and settings yield identical bytes"}
    files["audit_quality.json"] = canonical_json(report)
    train_metrics = report["per_split"]["train"]["rule_matches"]
    validation_metrics = report["per_split"]["validation"]["rule_matches"]
    val_interval = validation_metrics["wilson_95pct"]
    summary = {
        "schema_version": SCHEMA,
        "source": {**sources, **export_source},
        "selection_rule": rule,
        "max_images_per_fragment": max_images_per_fragment,
        "splits": stats,
        "human_valid_labels_among_proposals": label_split_counts,
        "audit_pilot": {"train": train_metrics, "validation_held_out": validation_metrics,
                        "test_is_independent_ground_truth": False},
        "qualitative_review_observations": {
            "source": "single reviewer feedback; observations not quantitatively tested",
            "generic_fragments": "Broad claims such as realistic lighting seem compatible with many images, reducing discriminative value",
            "image_types": "Gameplay screenshots appeared easier to match than menus, cinematic frames and covers",
            "reviewer_label_basis": "Some valid/partial decisions used prior domain knowledge about which game was shown",
            "recommended_reporting": "Describe as observed annotation limitations, not as measured dataset-wide rates",
        },
        "policy": {
            "training_pairs": "provisional weak teacher pseudo-positives, not human-verified ground truth",
            "validation_pairs": "teacher-conditioned proposals, NOT validation ground truth",
            "test_pairs": "teacher-conditioned diagnostic proposals, NOT independent test labels",
            "student_evaluation": "requires separately designed human-annotated retrieval evaluation",
            "group_ids_for_positive_selection": False,
            "only_forward_rank1_and_reverse_top5_by_default": rule == "mutual_rank1",
            "no_cosine_threshold": True,
            "partial_annotations": "veto only, not treated as positive or automatically as hard negative",
            "ambiguous_generic_texts": "manual review required; no unsupported generic-language claim",
            "auditor_domain_knowledge": "some labels may reflect known game identity, not only visual evidence",
            "teacher_selection_bias": True,
            "visual_content_types": "gameplay versus menus, covers, cutscenes not automatically classified",
            "85_percent_quality_confirmed": bool(val_interval and val_interval[0] >= 0.85),
            "perceptual_cross_group_near_duplicates_audited": False,
            "image_augmentation_performed": False,
            "model_training_performed": False,
            "output_is_final_independent_benchmark": False,
        },
    }
    files["summary.json"] = canonical_json(summary)
    identity = {"schema_version": SCHEMA, "source": summary["source"],
                "selection_rule": rule, "max_images_per_fragment": max_images_per_fragment,
                "files": {name: sha256(body) for name, body in sorted(files.items())}}
    version_id = f"pairs-v1-{sha256(canonical_json(identity))[:16]}"
    files["manifest.json"] = canonical_json({
        "schema_version": SCHEMA, "paired_dataset_id": version_id,
        "source_candidate_id": sources["candidate_id"],
        "source_audit_id": export_source["audit_id"],
        "immutable": True,
        "files": {name: {"bytes": len(body), "sha256": sha256(body)}
                  for name, body in sorted(files.items())},
    })
    return version_id, files, summary


def write_version(root: Path, version_id: str, files: dict[str, bytes]) -> Path:
    dest = root / version_id
    dest.mkdir(parents=True, exist_ok=True)
    for name in sorted(n for n in files if n != "manifest.json") + ["manifest.json"]:
        path = dest / name
        if path.exists():
            if path.read_bytes() != files[name]:
                raise ValueError(f"Immutable version conflict: {path}")
            continue
        auditlib.atomic_write(path, files[name])
    return dest


def load_everything(candidate_dir: Path, split_dir: Path, fragment_dir: Path,
                    audit_dir: Path, export_dir: Path
                    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, dict]],
                               dict[str, dict[str, Any]], dict[str, str], dict[str, Any]]:
    candidates, sources = auditlib.load_source_candidates(candidate_dir, split_dir, fragment_dir)
    labels, export_source, _ = verify_annotations(audit_dir, export_dir, sources)
    _, fragment_files, _ = auditlib.verify_version(
        fragment_dir, "fragments", "fragments_id",
        {f"{name}_fragments.jsonl" for name in SPLITS} | {"summary.json"})
    fragments = {}
    for name in SPLITS:
        fragments[name] = {r["fragment_id"]: r for r in splitlib.load_jsonl(
            fragment_files[f"{name}_fragments.jsonl"], f"{name}_fragments.jsonl")
            if r["eligible_for_pair_mining"]}
    return candidates, fragments, labels, sources, export_source


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates-dir", type=Path)
    parser.add_argument("--splits-dir", type=Path)
    parser.add_argument("--fragments-dir", type=Path)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--export-dir", type=Path,
                        help="Default: audit_exports/<audit-id>/reviewer1")
    parser.add_argument("--reviewer", default="reviewer1")
    parser.add_argument("--rule", choices=RULES, default="mutual_rank1")
    parser.add_argument("--max-images-per-fragment", type=int, default=3)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--check-only", action="store_true", help="Validate inputs and inspect pilot without writing")
    args = parser.parse_args(argv)
    try:
        candidates_dir = auditlib.resolve_version(args.candidates_dir, auditlib.CANDIDATES_ROOT,
                                                   "candidates-v1-*", "candidates")
        splits_dir = auditlib.resolve_version(args.splits_dir, auditlib.SPLITS_ROOT,
                                              "split-v1-*", "split")
        fragments_dir = auditlib.resolve_version(args.fragments_dir, auditlib.FRAGMENTS_ROOT,
                                                 "fragments-v1-*", "fragments")
        audit_dir = auditlib.resolve_version(args.audit_dir, auditlib.AUDITS_ROOT,
                                             "audit-v1-*", "audit")
        export_dir = args.export_dir or auditlib.EXPORTS_ROOT / audit_dir.name / args.reviewer
        candidates, fragments, labels, sources, export_source = load_everything(
            candidates_dir, splits_dir, fragments_dir, audit_dir, export_dir)
        version_id, files, report = assemble_dataset(
            candidates, fragments, labels, sources, export_source,
            rule=args.rule, max_images_per_fragment=args.max_images_per_fragment)
        print("P2 Task 07: conservative teacher-filtered weak pairs (NOT evaluation ground truth)")
        print("Audit pilot TRAIN:", report["audit_pilot"]["train"])
        print("Audit held-out VALIDATION:", report["audit_pilot"]["validation_held_out"])
        for name in SPLITS:
            info = report["splits"][name]
            print(f"{name}: {info['selected']} provisional proposals / {info['total_images']} images "
                  f"({info['coverage_fraction']:.1%} covered), audit vetoes={info['vetoed_by_human_partial_invalid_or_unreviewable']}")
        if args.check_only:
            print("Checks passed; --check-only did not write files")
        else:
            output = write_version(args.output_root, version_id, files)
            print("Saved immutable version:", output)
            print("Test proposals are NOT a gold-standard evaluation dataset")
        return 0
    except Exception as exc:
        print(f"[ERROR] P2 Task 07: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
