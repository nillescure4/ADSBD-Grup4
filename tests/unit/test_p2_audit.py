"""Task 06 unit tests: no MinIO, no model weights, no Streamlit required."""

import json
from pathlib import Path
import random

import pytest

from src.p2.dataset_preparation import audit_pairs as audit


def candidate(split, i, *, score=0.4, mutual=False, capped=False, game=None):
    g = i + 1 if game is None else game
    return {
        "image_id": f"images/{split}_{i:04d}.jpg",
        "fragment_id": f"fragment:{split}:{i:04d}",
        "image_to_text_rank": i % 5 + 1,
        "cosine_similarity": score,
        "split": split,
        "mutual_topk": mutual,
        "text": f"Description fragment for item {i}",
        "fragment_text_id": f"rawg:{split}:{i}",
        "text_to_image_rank_topk": 1 if mutual else None,
        "top1_top2_margin": 0.01,
        "audit_pair_id": "pair:" + audit.sha256(f"{split}|images/{split}_{i:04d}.jpg|fragment:{split}:{i:04d}".encode())[:24],
        "image_bucket": "3.trusted-zone", "image_key": f"images/{split}_{i:04d}.jpg",
        "image_sha256": "a" * 64, "image_group": f"game:{split}:{g}",
        "in_capped_selection": capped, "teacher_conditioned": True,
    }


def population(n=170):
    data = {}
    for si, name in enumerate(audit.SPLITS):
        rows = [candidate(name, i, score=round(0.20 + i / (n - 1) * 0.35, 7),
                          mutual=bool(i % 2), capped=bool((i // 2) % 2))
                for i in range(n)]
        data[name] = rows
    return data


def fake_sources():
    return {"candidate_id": "candidates-v1-" + "1" * 16,
            "candidate_manifest_sha256": "a" * 64,
            "split_id": "split-v1-" + "2" * 16,
            "split_manifest_sha256": "b" * 64,
            "fragments_id": "fragments-v1-" + "3" * 16,
            "fragments_manifest_sha256": "c" * 64}


def save_version(folder, version_key, files, extra=None):
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": 1, version_key: folder.name,
                "files": {name: {"bytes": len(body), "sha256": audit.sha256(body)}
                          for name, body in files.items()}, **(extra or {})}
    for name, content in files.items():
        (folder / name).write_bytes(content)
    (folder / "manifest.json").write_bytes(audit.canonical_json(manifest))
    return manifest


def source_tree(tmp_path, *, corrupt_candidate=False, wrong_fragment_text=False):
    source = fake_sources()
    root = tmp_path
    sdir = root / source["split_id"]
    fdir = root / source["fragments_id"]
    cdir = root / source["candidate_id"]
    sfiles = {}
    ffiles = {}
    cfiles = {}
    csummary = {"sources": {}, "splits": {}}
    for split in audit.SPLITS:
        image_id = f"images/{split}.jpg"
        frag_id = f"fragment:{split}"
        content = f"A peaceful settlement in {split}."
        sfiles[f"{split}_images.jsonl"] = audit.jsonl([{
            "image_id": image_id, "trusted_object_key": image_id,
            "trusted_object_sha256": "a" * 64, "trusted_bucket": "3.trusted-zone",
            "group_id": f"game:{split}", "eligible_for_grouped_split": True,
        }])
        ffiles[f"{split}_fragments.jsonl"] = audit.jsonl([{
            "fragment_id": frag_id, "text_id": f"text:{split}", "text": content,
            "split": split, "eligible_for_pair_mining": True,
        }])
        item = {"image_id": image_id, "fragment_id": frag_id,
                "split": split, "text": content + ("x" if wrong_fragment_text else ""),
                "fragment_text_id": f"text:{split}", "cosine_similarity": 0.4,
                "mutual_topk": True, "image_to_text_rank": 1,
                "text_to_image_rank_topk": 1, "top1_top2_margin": 0.01}
        cfiles[f"{split}_candidates.jsonl"] = audit.jsonl([item])
        cfiles[f"{split}_capped_candidates.jsonl"] = audit.jsonl([item])
        csummary["splits"][split] = {"topk_candidates": 1, "capped_candidates": 1}
    sfiles["summary.json"] = audit.canonical_json({"splits": {}})
    ffiles["summary.json"] = audit.canonical_json({"splits": {}})
    sm = save_version(sdir, "split_id", sfiles)
    fm = save_version(fdir, "fragments_id", ffiles, extra={"source_split_id": sdir.name})
    csummary["sources"]["split_manifest_sha256"] = audit.sha256((sdir / "manifest.json").read_bytes())
    csummary["sources"]["fragments_manifest_sha256"] = audit.sha256((fdir / "manifest.json").read_bytes())
    cfiles["summary.json"] = audit.canonical_json(csummary)
    save_version(cdir, "candidate_id", cfiles,
                 extra={"source_split_id": sdir.name, "source_fragments_id": fdir.name,
                        "human_verified_positive_pairs": 0})
    if corrupt_candidate:
        (cdir / "train_candidates.jsonl").write_text("{}\n", encoding="utf-8")
    return cdir, sdir, fdir


def test_split_allocation():
    assert audit.split_allocations(120) == {"train": 72, "validation": 36, "test": 12}
    assert sum(audit.split_allocations(121).values()) == 121
    with pytest.raises(ValueError):
        audit.split_allocations(5)


def test_score_bands():
    rows = [candidate("train", i, score=float(i)) for i in range(10)]
    lower, upper = audit.quantiles(rows)
    assert (lower, upper) == (3, 6)
    assert audit.score_band(3, (lower, upper)) == "low"
    assert audit.score_band(5, (lower, upper)) == "medium"
    assert audit.score_band(7, (lower, upper)) == "high"


def test_deterministic_stratified_sample():
    data = population()
    vid, files, summary = audit.build_sample(data, fake_sources())
    next_id, next_files, _ = audit.build_sample(data, fake_sources())
    assert vid == next_id
    assert files == next_files
    assert vid.startswith("audit-v1-")
    assert len(audit.splitlib.load_jsonl(files["audit_sample.jsonl"], "sample")) == 120
    assert summary["quotas"] == {"train": 72, "validation": 36, "test": 12}
    assert all(v["selected"] == summary["quotas"][k] for k, v in summary["per_split"].items())


def test_sampling_different_seed_changes_selection():
    data = population()
    a, *_ = audit.build_sample(data, fake_sources(), seed=42)
    b, *_ = audit.build_sample(data, fake_sources(), seed=43)
    assert a != b


def test_sample_unique_games_and_images():
    data = population()
    _, files, _ = audit.build_sample(data, fake_sources())
    rows = audit.splitlib.load_jsonl(files["audit_sample.jsonl"], "sample")
    assert len({r["image_id"] for r in rows}) == 120
    assert len({r["image_group"] for r in rows}) == 120
    assert len({r["audit_pair_id"] for r in rows}) == 120
    assert sum(r["split"] == "train" for r in rows) == 72


def test_test_samples_never_ground_truth():
    _, files, _ = audit.build_sample(population(), fake_sources())
    rows = audit.splitlib.load_jsonl(files["audit_sample.jsonl"], "sample")
    assert {r["audit_role"] for r in rows if r["split"] == "test"} == {"teacher_diagnostic_only"}
    assert all(r["audit_role"] == "calibration_audit" for r in rows if r["split"] != "test")


def test_version_write_read_roundtrip(tmp_path):
    vid, files, summary = audit.build_sample(population(), fake_sources())
    folder = audit.write_sample(tmp_path, vid, files)
    rows, loaded, digest = audit.read_sample(folder)
    assert len(rows) == 120
    assert loaded == summary
    assert len(digest) == 64
    assert audit.write_sample(tmp_path, vid, files) == folder


def test_immutable_sample_rejects_conflict(tmp_path):
    vid, files, _ = audit.build_sample(population(), fake_sources())
    audit.write_sample(tmp_path, vid, files)
    changed = dict(files)
    changed["summary.json"] = b"{}"
    with pytest.raises(ValueError, match="Immutable"):
        audit.write_sample(tmp_path, vid, changed)


def test_corruption_detected(tmp_path):
    vid, files, _ = audit.build_sample(population(), fake_sources())
    folder = audit.write_sample(tmp_path, vid, files)
    (folder / "audit_sample.jsonl").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Changed"):
        audit.read_sample(folder)


def test_source_manifest_and_pair_validation(tmp_path):
    cdir, sdir, fdir = source_tree(tmp_path)
    records, sources = audit.load_source_candidates(cdir, sdir, fdir)
    assert len(records["train"]) == len(records["validation"]) == len(records["test"]) == 1
    assert records["train"][0]["in_capped_selection"] is True
    assert sources["split_id"] == sdir.name
    assert records["test"][0]["image_group"] == "game:test"


def test_source_changes_are_detected(tmp_path):
    cdir, sdir, fdir = source_tree(tmp_path, corrupt_candidate=True)
    with pytest.raises(ValueError, match="Changed"):
        audit.load_source_candidates(cdir, sdir, fdir)


def test_wrong_fragment_text_rejected(tmp_path):
    cdir, sdir, fdir = source_tree(tmp_path, wrong_fragment_text=True)
    with pytest.raises(ValueError, match="Invalid candidate"):
        audit.load_source_candidates(cdir, sdir, fdir)


def test_missing_source_manifest_link_rejected(tmp_path):
    cdir, sdir, fdir = source_tree(tmp_path)
    cfiles = {p.name: p.read_bytes() for p in cdir.iterdir() if p.name != "manifest.json"}
    audit_summary = json.loads(cfiles["summary.json"])
    audit_summary["sources"]["split_manifest_sha256"] = "0" * 64
    cfiles["summary.json"] = audit.canonical_json(audit_summary)
    save_version(cdir, "candidate_id", cfiles,
                 extra={"source_split_id": sdir.name, "source_fragments_id": fdir.name,
                        "human_verified_positive_pairs": 0})
    with pytest.raises(ValueError, match="not consistent"):
        audit.load_source_candidates(cdir, sdir, fdir)


def test_sqlite_annotations_are_idempotent_and_revisable(tmp_path):
    vid, files, _ = audit.build_sample(population(), fake_sources())
    folder = audit.write_sample(tmp_path, vid, files)
    rows, _, digest = audit.read_sample(folder)
    path = audit.annotation_db_path(vid, tmp_path / "annotations")
    ident = rows[0]["audit_pair_id"]
    audit.save_annotation(path, rows, digest, pair_id=ident, reviewer="reviewer1", label="partial", notes="theme")
    audit.save_annotation(path, rows, digest, pair_id=ident, reviewer="reviewer1", label="valid", notes="visible")
    existing = audit.read_annotations(path, "reviewer1", digest)
    assert len(existing) == 1
    assert existing[ident]["label"] == "valid"
    assert existing[ident]["notes"] == "visible"
    assert audit.read_annotations(path, "reviewer2", digest) == {}


def test_reviewer_id_validation_and_bad_label(tmp_path):
    vid, files, _ = audit.build_sample(population(), fake_sources())
    folder = audit.write_sample(tmp_path, vid, files)
    rows, _, digest = audit.read_sample(folder)
    path = audit.annotation_db_path(vid, tmp_path / "db")
    for reviewer in ("", "../bad", "bad name", "💥"):
        with pytest.raises(ValueError):
            audit.save_annotation(path, rows, digest, pair_id=rows[0]["audit_pair_id"],
                                  reviewer=reviewer, label="valid")
    with pytest.raises(ValueError):
        audit.save_annotation(path, rows, digest, pair_id=rows[0]["audit_pair_id"],
                              reviewer="reviewer1", label="correct")


def test_out_of_sample_annotation_rejected(tmp_path):
    vid, files, _ = audit.build_sample(population(), fake_sources())
    folder = audit.write_sample(tmp_path, vid, files)
    rows, _, digest = audit.read_sample(folder)
    with pytest.raises(ValueError, match="does not belong"):
        audit.save_annotation(tmp_path / "db.sqlite3", rows, digest,
                              pair_id="pair:not-here", reviewer="reviewer1", label="valid")


def test_export_analysis_labels_not_positive_training_labels(tmp_path):
    vid, files, _ = audit.build_sample(population(), fake_sources())
    folder = audit.write_sample(tmp_path / "audits", vid, files)
    rows, _, digest = audit.read_sample(folder)
    root = tmp_path / "db"
    db_path = audit.annotation_db_path(vid, root)
    for label, row in zip(("valid", "partial", "invalid", "unreviewable"), rows):
        audit.save_annotation(db_path, rows, digest, pair_id=row["audit_pair_id"],
                              reviewer="reviewer1", label=label)
    location, summary = audit.export_report(folder, "reviewer1",
                                             annotation_root=root, output_root=tmp_path / "exports")
    assert (location / "labels.jsonl").is_file()
    assert summary["total_labeled"] == 4
    assert summary["remaining"] == 116
    assert summary["by_group"]["all"]["rated_count"] == 3
    assert summary["by_group"]["all"]["valid_fraction_of_rated"] == 0.3333
    assert summary["policy"]["partial_counted_as_valid"] is False
    assert summary["policy"]["test_teacher_candidates_not_independent_ground_truth"] is True


def test_status_cli_local_only(tmp_path, capsys):
    vid, files, _ = audit.build_sample(population(), fake_sources())
    folder = audit.write_sample(tmp_path / "audits", vid, files)
    assert audit.main(["status", "--audit-dir", str(folder),
                       "--annotations-root", str(tmp_path / "db")]) == 0
    assert "0/120" in capsys.readouterr().out


def test_sample_requires_enough_distinct_images():
    one = candidate("train", 0)
    with pytest.raises(ValueError, match="distinct images"):
        audit.sample_split([one] * 20, 2, 42)


def test_id_is_stable_even_when_input_order_changes():
    data = population()
    vid, files, _ = audit.build_sample(data, fake_sources())
    for records in data.values():
        random.Random(42).shuffle(records)
    other_id, other_files, _ = audit.build_sample(data, fake_sources())
    assert (vid, files) == (other_id, other_files)
