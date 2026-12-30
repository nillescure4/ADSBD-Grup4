"""Task 07 conservative weak supervision, label provenance and leakage tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from src.p2.dataset_preparation import build_pair_dataset as p7
from src.p2.dataset_preparation import audit_pairs as a6
from src.p2.dataset_preparation import split_corpus as s3


def candidate(image="i1", fragment="f1", *, split="train", rank=1, mutual=True,
              capped=True, score=0.4, group="game:1"):
    pair_id = "pair:" + p7.sha256(f"{split}|{image}|{fragment}".encode())[:24]
    return {
        "audit_pair_id": pair_id, "image_id": image, "fragment_id": fragment,
        "split": split, "image_to_text_rank": rank,
        "cosine_similarity": score, "mutual_topk": mutual,
        "in_capped_selection": capped, "text": "A bright forest under moonlight.",
        "fragment_text_id": "text:source", "image_bucket": "3.trusted-zone",
        "image_key": image, "image_sha256": "a" * 64,
        "image_group": group, "text_to_image_rank_topk": 1 if mutual else None,
    }


def fragment(frag="f1", *, split="train", group="game:2"):
    value = "A bright forest under moonlight."
    return {
        "fragment_id": frag, "split": split, "text_id": "text:source",
        "group_id": group, "text": value, "fragment_sha256": p7.sha256(value.encode()),
        "start_char": 10, "end_char": 10 + len(value),
        "token_count_including_special": 9,
        "eligible_for_pair_mining": True,
    }


def labeled(row, label="valid"):
    return {
        "audit_pair_id": row["audit_pair_id"], "label": label,
        "split": row["split"], "image_id": row["image_id"],
        "fragment_id": row["fragment_id"], "mutual_topk": row["mutual_topk"],
        "in_capped_selection": row["in_capped_selection"],
        "image_to_text_rank": row["image_to_text_rank"],
        "cosine_similarity": row["cosine_similarity"],
        "score_band": "high", "reviewer": "reviewer1",
        "audit_role": "teacher_diagnostic_only" if row["split"] == "test"
                     else "calibration_audit",
    }


def tiny_dataset():
    rows = {name: [candidate(f"{name}-img", f"{name}-frag", split=name)] for name in p7.SPLITS}
    frags = {name: {f"{name}-frag": fragment(f"{name}-frag", split=name)} for name in p7.SPLITS}
    labels = {row["audit_pair_id"]: labeled(row) for values in rows.values() for row in values}
    sources = {"candidate_id": "candidates-v1-1234567890abcdef", "split_id": "split-v1-1234567890abcdef",
               "fragments_id": "fragments-v1-1234567890abcdef"}
    export = {"audit_id": "audit-v1-1234567890abcdef", "reviewer": "reviewer1", "labels": 3}
    return rows, frags, labels, sources, export


def test_mutual_rank1_requires_both():
    assert p7.matches_rule(candidate(), "mutual_rank1")
    assert not p7.matches_rule(candidate(mutual=False), "mutual_rank1")
    assert not p7.matches_rule(candidate(rank=2), "mutual_rank1")


def test_other_rule_definitions():
    assert p7.matches_rule(candidate(rank=2, mutual=True), "mutual")
    assert p7.matches_rule(candidate(rank=1, mutual=False), "rank1")
    assert p7.matches_rule(candidate(rank=2, capped=True), "mutual_capped")
    assert not p7.matches_rule(candidate(capped=False), "mutual_capped")


def test_bad_rule_rejected():
    with pytest.raises(ValueError):
        p7.matches_rule(candidate(), "same_game")


def test_wilson_interval_extremes():
    assert p7.wilson_interval(0, 0) is None
    assert p7.wilson_interval(0, 10)[0] == 0
    assert p7.wilson_interval(10, 10)[1] == 1
    assert p7.wilson_interval(7, 7)[0] < 0.85


def test_wilson_invalid_counts():
    with pytest.raises(ValueError):
        p7.wilson_interval(5, 3)


def test_score_audit_partials_not_positive():
    values = [labeled(candidate("i1", "f1"), "valid"),
              labeled(candidate("i2", "f2"), "partial"),
              labeled(candidate("i3", "f3"), "invalid")]
    stats = p7.score_audit(values, "mutual_rank1")
    assert stats["valid_fraction_of_rated"] == 0.3333
    assert stats["partial"] == 1 and stats["invalid"] == 1


def test_score_audit_empty():
    assert p7.score_audit([], "mutual_rank1")["valid_fraction_of_rated"] is None


def test_veto_all_nonpositive_labels():
    rows = [candidate(f"i{i}", f"f{i}") for i in range(4)]
    labels = {r["audit_pair_id"]: labeled(r, l) for r, l in zip(rows,
                                      ("valid", "partial", "invalid", "unreviewable"))}
    selected, stats = p7.choose_rows(rows, labels, "mutual_rank1", 3)
    assert len(selected) == 1
    assert stats["vetoed_by_human_partial_invalid_or_unreviewable"] == 3


def test_same_game_metadata_never_required():
    rows = [candidate("i1", "f1", group="game:999")]
    picked, _ = p7.choose_rows(rows, {}, "mutual_rank1", 3)
    assert len(picked) == 1


def test_fragment_cap_only_uses_teacher_fields():
    rows = [candidate(f"i{i}", "same", score=0.6 - i*0.05) for i in range(6)]
    picked, stats = p7.choose_rows(rows, {}, "mutual_rank1", 3)
    assert len(picked) == 3
    assert stats["removed_due_to_fragment_cap"] == 3
    assert [r["image_id"] for r in picked] == ["i0", "i1", "i2"]


def test_one_image_one_pair_for_nonrank1_rules():
    rows = [candidate("i1", "f1", rank=2, score=.45), candidate("i1", "f2", rank=1, score=.4)]
    picked, stats = p7.choose_rows(rows, {}, "mutual", 3)
    assert len(picked) == 1
    assert stats["removed_due_to_one_pair_per_image"] == 1


def test_invalid_cap_rejected():
    with pytest.raises(ValueError):
        p7.choose_rows([candidate()], {}, "mutual_rank1", 0)


def test_pair_record_cross_split_rejected():
    with pytest.raises(ValueError):
        p7.pair_record(candidate(), fragment(split="validation"), split="train", human_label=None)


def test_pair_record_contains_source_hash_and_non_gold_status():
    row = p7.pair_record(candidate(), fragment(), split="train", human_label="valid")
    assert row["image_sha256"] == "a" * 64
    assert row["fragment_start_char"] == 10
    assert row["supervision_status"].startswith("weak_teacher")
    assert row["image_group_id"] != row["fragment_source_group_id"]


def test_assemble_never_calls_test_gold():
    rows, frags, labels, sources, export = tiny_dataset()
    name, files, summary = p7.assemble_dataset(rows, frags, labels, sources, export)
    assert name.startswith("pairs-v1-")
    t = s3.load_jsonl(files["test_teacher_diagnostics.jsonl"], "test")
    assert t[0]["supervision_status"] == "test_teacher_diagnostic_not_ground_truth"
    assert summary["policy"]["output_is_final_independent_benchmark"] is False
    assert summary["policy"]["85_percent_quality_confirmed"] is False
    assert "test_pairs.jsonl" not in files


def test_assemble_deterministic_version_and_content():
    inputs = tiny_dataset()
    version, files, _ = p7.assemble_dataset(*inputs)
    version2, files2, _ = p7.assemble_dataset(*inputs)
    assert version == version2 and files == files2
    assert json.loads(files["manifest.json"])["paired_dataset_id"] == version


def test_human_partial_label_removed_from_training_not_added():
    rows, frags, labels, sources, export = tiny_dataset()
    train = rows["train"][0]
    labels[train["audit_pair_id"]]["label"] = "partial"
    _, files, summary = p7.assemble_dataset(rows, frags, labels, sources, export)
    assert s3.load_jsonl(files["train_weak_pairs.jsonl"], "train") == []
    assert summary["splits"]["train"]["vetoed_by_human_partial_invalid_or_unreviewable"] == 1


def test_immutable_version_writes_and_blocks_conflicts(tmp_path):
    version, files, _ = p7.assemble_dataset(*tiny_dataset())
    d = p7.write_version(tmp_path, version, files)
    p7.write_version(tmp_path, version, files)
    assert (d / "manifest.json").is_file()
    altered = dict(files)
    altered["train_weak_pairs.jsonl"] = b"changed"
    with pytest.raises(ValueError):
        p7.write_version(tmp_path, version, altered)


def test_audit_quality_reports_separate_calibration_validation():
    rows, frags, labels, sources, export = tiny_dataset()
    _, files, _ = p7.assemble_dataset(rows, frags, labels, sources, export)
    report = json.loads(files["audit_quality.json"])
    assert report["per_split"]["train"]["rule_matches"]["valid"] == 1
    assert report["per_split"]["validation"]["rule_matches"]["valid"] == 1
    assert report["test_is_teacher_conditioned_diagnostic_only"] is True


def test_verify_annotations_source_mismatch_fails(tmp_path):
    audit_dir = tmp_path / "audit-v1-0000000000000000"
    audit_dir.mkdir()
    row = candidate()
    row.update({"audit_role": "calibration_audit", "score_band": "high"})
    file1 = a6.jsonl([row])
    file2 = a6.canonical_json({"sample_size": 1, "quotas": {"train": 1},
                              "source": {"candidate_id": "DIFFERENT"}})
    (audit_dir / "audit_sample.jsonl").write_bytes(file1)
    (audit_dir / "summary.json").write_bytes(file2)
    (audit_dir / "manifest.json").write_bytes(a6.canonical_json({
        "schema_version": 1, "audit_id": audit_dir.name,
        "files": {"audit_sample.jsonl": {"bytes": len(file1), "sha256": a6.sha256(file1)},
                  "summary.json": {"bytes": len(file2), "sha256": a6.sha256(file2)}}}))
    with pytest.raises(ValueError, match="different Task"):
        p7.verify_annotations(audit_dir, tmp_path / "anything", {"candidate_id": "CORRECT"})


def test_verify_annotations_missing_files_fails(tmp_path):
    with pytest.raises((FileNotFoundError, ValueError)):
        p7.verify_annotations(tmp_path / "audit-v1-0000000000000000", tmp_path, {})
