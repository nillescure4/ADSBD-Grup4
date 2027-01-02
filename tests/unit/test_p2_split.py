"""Offline unit tests for Task 03 reproducible game-grouped splits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.p2.dataset_preparation import split_corpus as split


def text_row(gid: int, description: str | None = None):
    value = description or f"An original game description number {gid} with distinct details."
    return {
        "game_id": gid, "group_id": f"game:{gid}",
        "text_id": f"rawg:{gid}:2026-10-09", "description_clean": value,
        "description_sha256": split.sha256(value.encode("utf-8")),
        "full_description_jina_status": "verified_metadata",
    }


def image_row(gid: int, suffix: int = 0, sha: str | None = None):
    key = f"images/{gid}_{suffix}.jpg"
    return {
        "image_id": key, "trusted_object_key": key,
        "trusted_object_sha256": sha or split.sha256(key.encode("utf-8")),
        "game_id": gid, "group_id": f"game:{gid}",
        "eligible_for_grouped_split": True,
        "provenance_status": "trusted_provenance_verified",
    }


def unresolved_image():
    key = "images/unresolved.jpg"
    return {
        "image_id": key, "trusted_object_key": key,
        "trusted_object_sha256": split.sha256(key.encode("utf-8")),
        "game_id": None, "group_id": None,
        "eligible_for_grouped_split": False,
        "provenance_status": "unresolved",
    }


def source_manifest():
    return {"dataset_id": "corpus-v1-0000000000000001", "schema_version": 1,
            "semantic_pairs": 0, "splits": 0}


def write_fake_corpus(root: Path, texts: list, images: list):
    version = root / source_manifest()["dataset_id"]
    version.mkdir(parents=True)
    files = {
        "texts.jsonl": split.jsonl(texts),
        "images.jsonl": split.jsonl(images),
        "unresolved_images.jsonl": split.jsonl([i for i in images if not i["eligible_for_grouped_split"]]),
        "summary.json": split.canonical_json({"policy": {"splits_created": False}}),
    }
    for name, body in files.items():
        (version / name).write_bytes(body)
    manifest = {
        **source_manifest(),
        "files": {name: {"sha256": split.sha256(body), "bytes": len(body)}
                  for name, body in files.items()},
    }
    (version / "manifest.json").write_bytes(split.canonical_json(manifest))
    return version


def test_exact_70_15_15_quotas():
    assert split.quotas(1010, (0.7, 0.15, 0.15)) == {
        "train": 707, "validation": 152, "test": 151,
    }


def test_stratified_game_split_complete_disjoint_and_deterministic():
    texts = [text_row(i) for i in range(1, 1011)]
    images = [image_row(i, j) for i in range(1, 1011) for j in range((i % 7) + 1)]
    source = source_manifest()
    args = (source, "f" * 64, texts, images)
    split_a, files_a, summary_a = split.create_split_files(*args, seed=42)
    split_b, files_b, summary_b = split.create_split_files(*args, seed=42)
    assert split_a == split_b
    assert files_a == files_b
    assert summary_a == summary_b
    assert [summary_a["splits"][name]["groups"] for name in split.SPLITS] == [707, 152, 151]
    assert summary_a["total_assigned_texts"] == 1010
    assert summary_a["total_assigned_images"] == len(images)
    assert summary_a["excluded_images"] == 0
    seen = set()
    for name in split.SPLITS:
        t = split.load_jsonl(files_a[f"{name}_texts.jsonl"], "t")
        im = split.load_jsonl(files_a[f"{name}_images.jsonl"], "im")
        assert len(t) == summary_a["splits"][name]["texts"]
        assert len(im) == summary_a["splits"][name]["images"]
        groups = {r["group_id"] for r in t} | {r["group_id"] for r in im}
        assert not (groups & seen)
        seen.update(groups)
    assert len(seen) == 1010
    assert json.loads(files_a["manifest.json"])["positive_pairs"] == 0
    assert summary_a["policy"]["metadata_used_to_label_positive_pairs"] is False


def test_seed_changes_assignments_but_rerun_is_stable():
    texts = [text_row(i) for i in range(1, 51)]
    images = [image_row(i) for i in range(1, 51)]
    version1, files1, _ = split.create_split_files(source_manifest(), "0" * 64, texts, images, seed=7)
    version2, files2, _ = split.create_split_files(source_manifest(), "0" * 64, texts, images, seed=8)
    assert version1 != version2
    assert files1["group_assignments.jsonl"] != files2["group_assignments.jsonl"]


def test_unverified_image_is_excluded_and_no_pair_is_inferred():
    images = [image_row(1), unresolved_image()]
    _, files, summary = split.create_split_files(source_manifest(), "f" * 64, [text_row(1)], images)
    assert summary["excluded_images"] == 1
    assert summary["total_assigned_images"] == 1
    assert split.load_jsonl(files["excluded_images.jsonl"], "excluded")[0]["split_exclusion_reason"] == "unverified_game_group"
    assert not any("positive_text_id" in row for row in split.load_jsonl(files["train_images.jsonl"], "images"))


def test_image_only_group_is_retained_and_no_pseudo_label_is_created():
    _, files, summary = split.create_split_files(source_manifest(), "f" * 64, [text_row(1)],
                                                   [image_row(1), image_row(2)])
    assert summary["total_groups"] == 2
    assert summary["total_assigned_images"] == 2
    assert summary["excluded_images"] == 0
    assert sum(info["groups_with_only_images"] for info in summary["splits"].values()) == 1
    assert any(r["group_id"] == "game:2" for r in split.load_jsonl(files["group_assignments.jsonl"], "groups"))


def test_identical_text_across_games_is_blocked():
    with pytest.raises(ValueError, match="identical text"):
        split.group_data([text_row(1, "Same text"), text_row(2, "Same text")], [])


def test_normalized_identical_text_across_games_is_blocked():
    with pytest.raises(ValueError, match="normalized-identical"):
        split.group_data([text_row(1, "HELLO   World"), text_row(2, "hello world")], [])


def test_identical_image_content_across_games_is_blocked():
    content_sha = "a" * 64
    with pytest.raises(ValueError, match="identical image"):
        split.group_data([text_row(1), text_row(2)],
                         [image_row(1, sha=content_sha), image_row(2, sha=content_sha)])


def test_unverified_group_claimed_eligible_is_rejected():
    bad = image_row(1)
    bad["provenance_status"] = "unresolved"
    with pytest.raises(ValueError, match="Unverified"):
        split.group_data([text_row(1)], [bad])


def test_invalid_or_duplicate_game_rows_rejected():
    with pytest.raises(ValueError, match="Repeated text game"):
        split.group_data([text_row(1), text_row(1)], [])
    bad = text_row(1)
    bad["group_id"] = "game:2"
    with pytest.raises(ValueError, match="Invalid Task 02 text"):
        split.group_data([bad], [])


def test_invalid_ratios_fail_early():
    for ratios in [(0.8, 0.15, 0.15), (0.7, 0.3, 0.0), (float("nan"), 0.15, 0.15)]:
        with pytest.raises(ValueError, match="ratios"):
            split.quotas(100, ratios)


def test_integrity_check_rejects_modified_corpus(tmp_path):
    path = write_fake_corpus(tmp_path, [text_row(1)], [image_row(1)])
    loaded, texts, images, digest = split.read_verified_corpus(path)
    assert len(texts) == len(images) == 1
    assert loaded["dataset_id"] == path.name and len(digest) == 64
    (path / "texts.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity check"):
        split.read_verified_corpus(path)


def test_unresolved_list_mismatch_is_rejected(tmp_path):
    path = write_fake_corpus(tmp_path, [text_row(1)], [image_row(1), unresolved_image()])
    original_manifest = json.loads((path / "manifest.json").read_bytes())
    wrong = b""
    (path / "unresolved_images.jsonl").write_bytes(wrong)
    original_manifest["files"]["unresolved_images.jsonl"] = {"sha256": split.sha256(wrong), "bytes": len(wrong)}
    (path / "manifest.json").write_bytes(split.canonical_json(original_manifest))
    with pytest.raises(ValueError, match="Unresolved image list"):
        split.read_verified_corpus(path)


def test_source_selection_requires_unambiguous_version(tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        split.resolve_corpus(None, tmp_path)
    a = write_fake_corpus(tmp_path, [text_row(1)], [image_row(1)])
    assert split.resolve_corpus(None, tmp_path) == a
    b = tmp_path / "corpus-v1-0000000000000002"
    b.mkdir()
    (b / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="--corpus-dir"):
        split.resolve_corpus(None, tmp_path)
    assert split.resolve_corpus(a, tmp_path) == a


def test_immutable_output_reuse_and_conflict(tmp_path):
    ident, files, _ = split.create_split_files(source_manifest(), "f" * 64, [text_row(1)], [image_row(1)])
    target = split.write_local(tmp_path, ident, files)
    assert target == split.write_local(tmp_path, ident, files)
    assert (target / "manifest.json").exists()
    with pytest.raises(ValueError, match="Immutable split"):
        split.write_local(tmp_path, ident, {**files, "summary.json": b"conflict"})


def test_main_runs_on_local_corpus_without_minio(tmp_path, capsys):
    write_fake_corpus(tmp_path / "corpora", [text_row(1), text_row(2), text_row(3)],
                      [image_row(1), image_row(2), image_row(3)])
    status = split.main(["--corpus-root", str(tmp_path / "corpora"),
                         "--output-root", str(tmp_path / "splits")])
    assert status == 0
    assert "LEAKAGE-SAFE SPLITS" in capsys.readouterr().out
    assert len(list((tmp_path / "splits").glob("split-v1-*"))) == 1
