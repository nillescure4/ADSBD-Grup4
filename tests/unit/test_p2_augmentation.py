"""Task 08: immutable online train-only augmentation; no external MinIO in tests."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path

import pytest
from PIL import Image, ImageChops

from src.p2.augmentation import train_augmentation as p8
from src.p2.dataset_preparation import split_corpus as splitlib


def jpg_bytes() -> bytes:
    img = Image.new("RGB", (140, 90))
    pixels = img.load()
    for y in range(img.height):
        for x in range(img.width):
            pixels[x, y] = (x * 19 % 255, y * 31 % 255, (x * y * 7) % 255)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class FakeClient:
    def __init__(self, content: bytes):
        self.content = content
        self.calls = []

    def get_object(self, *, Bucket, Key):
        self.calls.append((Bucket, Key))
        return {"Body": io.BytesIO(self.content)}


def create_pair_dir(root: Path, *, content: bytes | None = None):
    content = content if content is not None else jpg_bytes()
    src = root / "pairs-v1-1234567890abcdef"
    src.mkdir(parents=True)
    fragment = "A quiet valley between bright green mountains."
    item = {
        "pair_id": "pair:xyz", "split": "train", "image_id": "images/example.jpg",
        "image_bucket": "3.trusted-zone", "image_key": "images/example.jpg",
        "image_sha256": hashlib.sha256(content).hexdigest(),
        "fragment_id": "fragment:abc", "fragment_text": fragment,
        "fragment_sha256": hashlib.sha256(fragment.encode()).hexdigest(),
        "human_audit_label_if_sampled": None,
        "supervision_status": "weak_teacher_pseudo_positive_not_human_ground_truth",
        "teacher_model": "jinaai/jina-clip-v2",
    }
    summary = {
        "schema_version": 1,
        "selection_rule": "mutual_rank1",
        "source": {"candidate_id": "candidates-v1-1234567890abcdef",
                   "audit_id": "audit-v1-1234567890abcdef"},
        "splits": {"train": {"selected": 1}, "validation": {"selected": 0},
                   "test": {"selected": 0}},
        "policy": {
            "training_pairs": "provisional weak teacher pseudo-positives, not human-verified ground truth",
            "output_is_final_independent_benchmark": False,
        },
    }
    raw_files = {
        "train_weak_pairs.jsonl": splitlib.jsonl([item]),
        "validation_teacher_proposals.jsonl": b"",
        "test_teacher_diagnostics.jsonl": b"",
        "summary.json": splitlib.canonical_json(summary),
    }
    manifest = {
        "schema_version": 1, "paired_dataset_id": src.name,
        "source_candidate_id": summary["source"]["candidate_id"],
        "source_audit_id": summary["source"]["audit_id"],
        "files": {name: {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
                  for name, b in raw_files.items()},
    }
    for name, body in raw_files.items():
        (src / name).write_bytes(body)
    (src / "manifest.json").write_bytes(splitlib.canonical_json(manifest))
    return src, item, content


@pytest.fixture
def fake_source(tmp_path):
    return create_pair_dir(tmp_path)


def patterned():
    with Image.open(io.BytesIO(jpg_bytes())) as img:
        return img.copy()


def test_policy_defaults_valid():
    p8.AugmentationPolicy().validate()


@pytest.mark.parametrize("arg", [
    {"min_crop_area": .89}, {"max_crop_area": 1.01},
    {"min_crop_area": 1., "max_crop_area": .99},
    {"brightness_delta": .101}, {"contrast_delta": -.01},
    {"saturation_delta": float("nan")},
    {"seed": -1}, {"seed": 2**64}, {"policy_version": 2},
])
def test_invalid_policy_rejected(arg):
    with pytest.raises(ValueError):
        replace(p8.AugmentationPolicy(), **arg).validate()


def test_aug_deterministic_for_same_pair_and_epoch():
    img = patterned()
    a = p8.apply_augmentation(img, p8.AugmentationPolicy(), epoch=0, pair_id="x")
    b = p8.apply_augmentation(img, p8.AugmentationPolicy(), epoch=0, pair_id="x")
    assert a.tobytes() == b.tobytes()


def test_aug_changes_across_epochs_and_pair_ids():
    img = patterned()
    p = p8.AugmentationPolicy()
    a = p8.apply_augmentation(img, p, epoch=0, pair_id="x")
    b = p8.apply_augmentation(img, p, epoch=1, pair_id="x")
    c = p8.apply_augmentation(img, p, epoch=0, pair_id="y")
    assert a.tobytes() != b.tobytes()
    assert a.tobytes() != c.tobytes()


def test_original_unchanged_and_dimensions_preserved():
    img = patterned()
    body = img.tobytes()
    augmented = p8.apply_augmentation(img, p8.AugmentationPolicy(), epoch=0, pair_id="x")
    assert img.tobytes() == body
    assert augmented.mode == "RGB" and augmented.size == img.size


def test_zero_change_policy_identity():
    img = patterned()
    p = p8.AugmentationPolicy(min_crop_area=1, max_crop_area=1,
                              brightness_delta=0, contrast_delta=0, saturation_delta=0)
    result = p8.apply_augmentation(img, p, epoch=99, pair_id="x")
    assert ImageChops.difference(img, result).getbbox() is None


def test_seed_validation():
    with pytest.raises(ValueError):
        p8.stable_seed(p8.AugmentationPolicy(), -1, "a")
    with pytest.raises(ValueError):
        p8.stable_seed(p8.AugmentationPolicy(), 0, "")


def test_source_and_version_deterministic(fake_source):
    path, _, _ = fake_source
    a, afiles, report = p8.create_policy_version(path, p8.AugmentationPolicy())
    b, bfiles, _ = p8.create_policy_version(path, p8.AugmentationPolicy())
    assert a == b and afiles == bfiles
    assert report["train_weak_pairs"] == 1
    assert report["images_copied"] == 0
    assert "test" not in ["train"]


def test_policy_change_changes_identity(fake_source):
    src, _, _ = fake_source
    a, _, _ = p8.create_policy_version(src, p8.AugmentationPolicy())
    b, _, _ = p8.create_policy_version(src, p8.AugmentationPolicy(seed=123))
    assert a != b


def test_immutable_version_and_load(fake_source, tmp_path):
    src, _, _ = fake_source
    version, files, _ = p8.create_policy_version(src, p8.AugmentationPolicy())
    dest = p8.write_version(tmp_path / "out" / version, files)
    p8.write_version(dest, files)
    assert p8.load_policy_version(dest, src) == p8.AugmentationPolicy()
    with pytest.raises(ValueError, match="conflict"):
        p8.write_version(dest, {**files, "config.json": b"changed"})


def test_tampered_config_detected(fake_source, tmp_path):
    src, _, _ = fake_source
    version, files, _ = p8.create_policy_version(src, p8.AugmentationPolicy())
    dest = p8.write_version(tmp_path / "out" / version, files)
    (dest / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        p8.load_policy_version(dest, src)


def test_tampered_source_manifest_detected(fake_source, tmp_path):
    src, _, _ = fake_source
    version, files, _ = p8.create_policy_version(src, p8.AugmentationPolicy())
    dest = p8.write_version(tmp_path / "out" / version, files)
    (src / "manifest.json").write_bytes(b"not json")
    with pytest.raises((json.JSONDecodeError, ValueError)):
        p8.load_policy_version(dest, src)


def test_tampered_train_pairs_detected(fake_source):
    src, _, _ = fake_source
    (src / "train_weak_pairs.jsonl").write_bytes(b"\n")
    with pytest.raises(ValueError):
        p8.read_train_pairs(src)


def test_source_only_accepts_train_and_expected_bucket(fake_source):
    src, _, _ = fake_source
    rows, _, _ = p8.read_train_pairs(src, expected_bucket="3.trusted-zone")
    assert len(rows) == 1 and rows[0]["split"] == "train"
    with pytest.raises(ValueError):
        p8.read_train_pairs(src, expected_bucket="different-bucket")


def test_injected_validation_pair_rejected(tmp_path):
    src, row, _ = create_pair_dir(tmp_path)
    row["split"] = "validation"
    raw = splitlib.jsonl([row])
    (src / "train_weak_pairs.jsonl").write_bytes(raw)
    manifest = json.loads((src / "manifest.json").read_bytes())
    manifest["files"]["train_weak_pairs.jsonl"] = {"bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest()}
    (src / "manifest.json").write_bytes(splitlib.canonical_json(manifest))
    with pytest.raises(ValueError, match="Unsafe"):
        p8.read_train_pairs(src)


def test_fragment_hash_tamper_detected(tmp_path):
    src, row, _ = create_pair_dir(tmp_path)
    row["fragment_text"] += " Fake appended text"
    raw = splitlib.jsonl([row])
    (src / "train_weak_pairs.jsonl").write_bytes(raw)
    manifest = json.loads((src / "manifest.json").read_bytes())
    manifest["files"]["train_weak_pairs.jsonl"] = {"bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest()}
    (src / "manifest.json").write_bytes(splitlib.canonical_json(manifest))
    with pytest.raises(ValueError):
        p8.read_train_pairs(src)


def test_verified_image_fetch_and_integrity(fake_source):
    _, row, content = fake_source
    client = FakeClient(content)
    image = p8.fetch_verified_image(client, row)
    assert image.mode == "RGB" and image.size == (140, 90)
    assert client.calls == [("3.trusted-zone", "images/example.jpg")]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        p8.fetch_verified_image(FakeClient(b"corrupt"), row)


def test_dataset_and_collate(fake_source, tmp_path):
    src, row, content = fake_source
    ver, files, _ = p8.create_policy_version(src, p8.AugmentationPolicy())
    dest = p8.write_version(tmp_path / "output" / ver, files)
    ds = p8.P2TrainPairDataset(pair_dir=src, augmentation_dir=dest,
                               client=FakeClient(content))
    assert len(ds) == 1
    sample = ds[0]
    assert sample["split"] == "train"
    assert sample["text"] == row["fragment_text"]
    assert sample["image"].size == (140, 90)
    assert sample["supervision"] == "weak_teacher_pseudo_positive"
    result = p8.collate_pil_pairs([sample])
    assert result["texts"] == [row["fragment_text"]]
    assert len(result["images"]) == 1
    assert result["pair_ids"] == ["pair:xyz"]
    ds.set_epoch(1)
    assert ds[0]["image"].tobytes() != sample["image"].tobytes()
    assert ds.__getstate__()["_client"] is None


def test_dataset_rejects_bad_epoch(fake_source, tmp_path):
    src, row, content = fake_source
    ver, files, _ = p8.create_policy_version(src, p8.AugmentationPolicy())
    dest = p8.write_version(tmp_path / "output" / ver, files)
    ds = p8.P2TrainPairDataset(pair_dir=src, augmentation_dir=dest, client=FakeClient(content))
    with pytest.raises(ValueError):
        ds.set_epoch(-1)


def test_collate_refuses_non_train():
    with pytest.raises(ValueError):
        p8.collate_pil_pairs([])
    with pytest.raises(ValueError):
        p8.collate_pil_pairs([{"split": "test"}])


def test_preview_grid(fake_source, tmp_path):
    src, _, content = fake_source
    ver, files, _ = p8.create_policy_version(src, p8.AugmentationPolicy())
    dest = p8.write_version(tmp_path / "output" / ver, files)
    ds = p8.P2TrainPairDataset(pair_dir=src, augmentation_dir=dest, client=FakeClient(content))
    grid = p8.preview_grid(ds, count=1, epoch=0)
    assert grid.size == (512, 212)
    with pytest.raises(ValueError):
        p8.preview_grid(ds, count=25, epoch=0)


def test_cli_check_only_no_write(fake_source, tmp_path):
    src, _, _ = fake_source
    out = tmp_path / "output"
    code = p8.main(["--pairs-dir", str(src), "--output-root", str(out), "--check-only"])
    assert code == 0
    assert not out.exists()


def test_cli_writes_metadata_only(fake_source, tmp_path):
    src, _, _ = fake_source
    out = tmp_path / "augmentation"
    assert p8.main(["--pairs-dir", str(src), "--output-root", str(out)]) == 0
    folders = list(out.glob("augmentation-v1-*"))
    assert len(folders) == 1
    assert sorted(x.name for x in folders[0].iterdir()) == ["config.json", "manifest.json", "summary.json"]
