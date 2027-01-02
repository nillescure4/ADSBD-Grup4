"""Tests for Task 10 without live MinIO or network access."""
from pathlib import Path
from unittest.mock import Mock
import hashlib
import json
import pytest
from src.p2.publication.publish_artifacts import (
    SOURCES, collect, publish, validate_bucket, read_version,
)


def make_version(tmp_path, category="pairs"):
    rel, pattern = SOURCES[category]
    name = {
        "corpus": "corpus-v1-1234567890abcdef", "splits": "split-v1-1234567890abcdef",
        "fragments": "fragments-v1-1234567890abcdef",
        "candidates": "candidates-v1-1234567890abcdef",
        "audits": "audit-v1-1234567890abcdef",
        "pairs": "pairs-v1-1234567890abcdef",
        "augmentation": "augmentation-v1-1234567890abcdef",
        "handoff": "handoff-v1-1234567890abcdef",
        "evaluation-samples": "evalsample-v1-1234567890abcdef",
        "evaluation-benchmark": "eval-v1-1234567890abcdef",
        "data-management-report": "dmreport-v1-1234567890abcdef",
    }[category]
    d = tmp_path / rel / name
    d.mkdir(parents=True)
    body = b'{"pair":1}\n'
    (d / "data.jsonl").write_bytes(body)
    (d / "manifest.json").write_text(json.dumps({
        "immutable": True,
        "files": {"data.jsonl": {"sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)}},
    }))
    return d


def absent(**kwargs):
    exc = Exception("not found")
    exc.response = {"Error": {"Code": "404"}}
    raise exc


def test_collect(tmp_path):
    make_version(tmp_path)
    rows = collect(tmp_path)
    assert len(rows) == 2
    assert rows[-1]["is_manifest"]
    assert rows[0]["key"].startswith("p2/dataset-preparation/pairs/")
    assert all(len(r["sha256"]) == 64 for r in rows)


def test_all_categories(tmp_path):
    for category in SOURCES:
        make_version(tmp_path, category)
    rows = collect(tmp_path)
    assert len(rows) == 2 * len(SOURCES)
    assert len({r["category"] for r in rows}) == len(SOURCES)


def test_single_category(tmp_path):
    make_version(tmp_path, "pairs")
    make_version(tmp_path, "handoff")
    rows = collect(tmp_path, categories={"handoff"})
    assert len(rows) == 2
    assert all(r["category"] == "handoff" for r in rows)


def test_local_mutation_rejected(tmp_path):
    d = make_version(tmp_path)
    (d / "data.jsonl").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Local SHA/size mismatch"):
        collect(tmp_path)


def test_missing_local_file(tmp_path):
    d = make_version(tmp_path)
    (d / "data.jsonl").unlink()
    with pytest.raises(ValueError, match="Missing regular file"):
        collect(tmp_path)


def test_previews_not_uploaded(tmp_path):
    d = make_version(tmp_path, "augmentation")
    (d / "previews").mkdir()
    (d / "previews" / "image.jpg").write_bytes(b"not a real image")
    rows = collect(tmp_path)
    assert len(rows) == 2
    assert not any("previews" in r["key"] for r in rows)


def test_immutable_true_required(tmp_path):
    d = make_version(tmp_path)
    manifest = json.loads((d / "manifest.json").read_text())
    manifest["immutable"] = False
    (d / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="immutable=true"):
        collect(tmp_path)


def test_existing_remote_sha_mismatch_no_overwrite(tmp_path):
    make_version(tmp_path)
    client = Mock()
    client.head_object.return_value = {"Metadata": {"sha256": "0" * 64}}
    with pytest.raises(ValueError, match="no overwrite"):
        publish(client, "p2-dataset", collect(tmp_path))
    client.upload_file.assert_not_called()


def test_existing_remote_missing_metadata_no_overwrite(tmp_path):
    make_version(tmp_path)
    client = Mock()
    client.head_object.return_value = {"Metadata": {}}
    with pytest.raises(ValueError, match="no overwrite"):
        publish(client, "p2-dataset", collect(tmp_path))
    client.upload_file.assert_not_called()


def test_existing_remote_wrong_size_no_overwrite(tmp_path):
    make_version(tmp_path)
    rows = collect(tmp_path)
    client = Mock()
    client.head_object.return_value = {
        "Metadata": {"sha256": rows[0]["sha256"]},
        "ContentLength": rows[0]["size_bytes"] + 1,
    }
    with pytest.raises(ValueError, match="size mismatch"):
        publish(client, "p2-dataset", rows)
    client.upload_file.assert_not_called()


def test_upload_manifest_last_and_idempotent(tmp_path):
    make_version(tmp_path)
    rows = collect(tmp_path)
    store = {}
    client = Mock()
    def head(*, Bucket, Key):
        if Key not in store:
            return absent(Bucket=Bucket, Key=Key)
        return {"Metadata": {"sha256": store[Key]}}
    def upload(path, bucket, key, ExtraArgs):
        store[key] = ExtraArgs["Metadata"]["sha256"]
    client.head_object.side_effect = head
    client.upload_file.side_effect = upload
    assert publish(client, "p2-dataset", rows)["uploaded"] == 2
    assert client.upload_file.call_args_list[-1].args[2].endswith("manifest.json")
    assert publish(client, "p2-dataset", rows)["verified"] == 2


def test_verify_does_not_upload(tmp_path):
    make_version(tmp_path)
    client = Mock()
    client.head_object.side_effect = absent
    stats = publish(client, "p2-dataset", collect(tmp_path), verify_only=True)
    assert stats["missing"] == 2
    client.upload_file.assert_not_called()


def test_source_modified_after_plan(tmp_path):
    d = make_version(tmp_path)
    rows = collect(tmp_path)
    (d / "data.jsonl").write_bytes(b"now changed")
    client = Mock()
    client.head_object.side_effect = absent
    with pytest.raises(ValueError, match="changed after planning"):
        publish(client, "p2-dataset", rows)
    client.upload_file.assert_not_called()


@pytest.mark.parametrize("name", [
    "trusted", "landing", "formatted", "trusted-p2", "BAD NAME", "x", "p2-x",
    "p2_dataset", "p2-my bucket",
])
def test_invalid_buckets(name):
    with pytest.raises(ValueError, match="dedicated P2 bucket"):
        validate_bucket(name)


def test_valid_buckets():
    assert validate_bucket("p2-dataset") == "p2-dataset"
    assert validate_bucket("p2-experiments") == "p2-experiments"


def test_symlink_rejected(tmp_path, monkeypatch):
    """Simulate a symlink without requiring Windows symlink privileges.

    This exercises the same security check as a real link, while allowing tests
    to run under a standard, non-administrator Windows account (WinError 1314).
    """
    d = make_version(tmp_path)
    target = d / "data.jsonl"
    real_is_symlink = Path.is_symlink

    def simulated_is_symlink(path):
        return path == target or real_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", simulated_is_symlink)
    with pytest.raises(ValueError, match="Missing regular file"):
        collect(tmp_path)


def test_symlink_version_rejected(tmp_path, monkeypatch):
    """Reject symlinked version directories without creating OS symlinks."""
    d = make_version(tmp_path)
    other = d.parent / "pairs-v1-0000000000000000"
    other.mkdir()
    real_is_symlink = Path.is_symlink

    def simulated_is_symlink(path):
        return path == other or real_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", simulated_is_symlink)
    with pytest.raises(ValueError, match="Symlink"):
        collect(tmp_path)


def test_unsafe_manifest_name_rejected(tmp_path):
    d = make_version(tmp_path)
    m = json.loads((d / "manifest.json").read_text())
    m["files"] = {"../outside": {"sha256": "0" * 64, "bytes": 1}}
    (d / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="Unsafe manifest entry"):
        collect(tmp_path)
