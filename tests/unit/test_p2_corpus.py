"""Offline unit tests for the P2 Task 02 versioned Trusted corpus builder."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path

import pytest

from src.p2.dataset_preparation import build_corpus as corpus


BUCKET = "3.trusted-zone"
TEXT_PREFIX = "texts/rawg/"
IMAGE_PREFIX = "images/"
STORAGE = {"buckets": {"trusted": BUCKET}, "trusted": {"texts_prefix": "texts"}}


class FakeS3:
    def __init__(self):
        self.objects = {}
        self.puts = []
        self.buckets = {BUCKET}

    def insert(self, key: str, data: bytes, bucket: str = BUCKET):
        self.objects[(bucket, key)] = data

    def get_object(self, *, Bucket, Key):
        from botocore.exceptions import ClientError
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "not found"}}, "GetObject")
        return {"Body": BytesIO(self.objects[(Bucket, Key)])}

    def get_paginator(self, operation):
        assert operation == "list_objects_v2"
        server = self

        class Paginator:
            def paginate(self, *, Bucket, Prefix):
                content = [
                    {"Key": key, "ETag": '"' + corpus.digest(body)[:32] + '"', "Size": len(body)}
                    for (bucket, key), body in sorted(server.objects.items())
                    if bucket == Bucket and key.startswith(Prefix)
                ]
                yield {"Contents": content}
        return Paginator()

    def head_bucket(self, *, Bucket):
        from botocore.exceptions import ClientError
        if Bucket not in self.buckets:
            raise ClientError({"Error": {"Code": "404", "Message": "not found"}}, "HeadBucket")

    def create_bucket(self, *, Bucket):
        self.buckets.add(Bucket)

    def put_object(self, *, Bucket, Key, Body, ContentType):
        self.puts.append((Bucket, Key))
        self.insert(Key, Body, bucket=Bucket)


def add_partition(store: FakeS3, day: str, rows: list[dict]):
    key = f"texts/rawg/collection_date={day}/game_details.parquet"
    body = corpus.json_bytes(rows)
    store.insert(key, body)
    checkpoint_key = f"texts/rawg/manifests/collection_date={day}.json"
    checkpoint = {"outputs": {key: corpus.digest(body)}, "rows": len(rows)}
    store.insert(checkpoint_key, corpus.json_bytes(checkpoint))
    return key, corpus.digest(body)


def add_image(store: FakeS3, key: str, data: bytes, game_id: int | None = None):
    store.insert(key, data)
    etag = corpus.digest(data)[:32]
    metadata = {"trusted_bucket": BUCKET, "trusted_object_key": key,
                "trusted_object_sha256": corpus.digest(data), "etag": etag,
                "model_id": "jinaai/jina-clip-v2", "model_revision": "fixed-revision"}
    if game_id is not None:
        metadata["game_id"] = game_id
    return metadata


def fake_decode(body):
    rows = json.loads(body)
    return rows, len(rows)


def test_latest_capture_before_empty_filter_and_full_text_index_status():
    store = FakeS3()
    add_partition(store, "2026-10-09", [{"id": 28, "description_clean": "Old description"},
                                        {"id": 29, "description_clean": "Stable"}])
    add_partition(store, "2026-11-01", [{"id": 28, "description_clean": ""},
                                        {"id": 30, "description_clean": "New game"}])
    texts, stats = corpus.load_latest_texts(store, BUCKET, "texts", {}, decode_parquet=fake_decode)
    assert [t["game_id"] for t in texts] == [29, 30]
    assert stats["latest_blank_game_ids"] == [28]
    assert stats["historical_rows"] == 4
    assert stats["jina_full_description_status"] == {"missing": 2}


def test_verified_provenance_and_unverified_backup_not_implicitly_paired(tmp_path):
    store = FakeS3()
    key_a = "images/trusted_a.jpg"
    key_b = "images/backup_b.jpg"
    meta_a = add_image(store, key_a, b"a-image", game_id=28)
    meta_b = add_image(store, key_b, b"b-image")
    prov = {"object_key": key_a, "game_id": 28,
            "etag": meta_a["etag"], "sha256": corpus.digest(b"a-image")}
    image_rows, _ = corpus.load_trusted_images(
        store, BUCKET, {"a": meta_a, "b": meta_b}, {key_a: prov})
    assert len(image_rows) == 2
    assert image_rows[0]["game_id"] is None
    assert image_rows[0]["eligible_for_grouped_split"] is False
    assert image_rows[1]["game_id"] == 28

    backup_root = tmp_path / "backup_data" / "rawg"
    (backup_root / "manifests").mkdir(parents=True)
    (backup_root / "images").mkdir()
    (backup_root / "images" / "b.jpg").write_bytes(b"b-image")
    manifest_row = {"local_path": "images/b.jpg", "sha256": corpus.digest(b"b-image"),
                    "source_game_id": 99}
    (backup_root / "manifests" / "images.jsonl").write_bytes(corpus.jsonl_bytes([manifest_row]))
    recovery = corpus.recover_backup_image_provenance(
        store, BUCKET, image_rows, backup_root, converter=lambda x: x)
    assert recovery["new_image_groups_verified"] == 1
    assert image_rows[0]["game_id"] == 99
    assert image_rows[0]["provenance_status"] == "backup_content_verified"
    assert not any("pair" in row for row in image_rows)


def test_bad_backup_hash_refuses_group_assignment(tmp_path):
    store = FakeS3()
    meta = add_image(store, "images/x.jpg", b"x")
    images, _ = corpus.load_trusted_images(store, BUCKET, {"x": meta}, {})
    backup = tmp_path / "rawg"
    (backup / "manifests").mkdir(parents=True)
    (backup / "images").mkdir()
    (backup / "images" / "x.jpg").write_bytes(b"x")
    (backup / "manifests" / "images.jsonl").write_bytes(corpus.jsonl_bytes([
        {"local_path": "images/x.jpg", "sha256": "0" * 64, "source_game_id": 5}]))
    with pytest.raises(ValueError, match="hash mismatch"):
        corpus.recover_backup_image_provenance(store, BUCKET, images, backup,
                                               converter=lambda x: x)
    assert images[0]["game_id"] is None


def test_stale_image_etag_fails():
    store = FakeS3()
    metadata = add_image(store, "images/a.jpg", b"bytes")
    metadata["etag"] = "changed"
    with pytest.raises(ValueError, match="stale Trusted object"):
        corpus.load_trusted_images(store, BUCKET, {"a": metadata}, {})


def test_text_checkpoint_mismatch_fails():
    store = FakeS3()
    key, _ = add_partition(store, "2026-11-01", [{"id": 50, "description_clean": "A"}])
    store.insert(key, b"modified")
    with pytest.raises(ValueError, match="checkpoint SHA-256 mismatch"):
        corpus.load_latest_texts(store, BUCKET, "texts", {}, decode_parquet=fake_decode)


def test_deterministic_manifest_and_immutable_local_directory(tmp_path):
    texts = [{"game_id": 1, "description_clean": "One"}]
    images = [{"image_id": "images/a.jpg", "eligible_for_grouped_split": False}]
    summary = {"policy": {"text_image_pairs_created": False, "splits_created": False}}
    ident1, files1 = corpus.build_files(texts, images, summary)
    ident2, files2 = corpus.build_files(texts, images, summary)
    assert ident1 == ident2
    assert files1 == files2
    target = corpus.write_local(tmp_path, ident1, files1)
    corpus.write_local(tmp_path, ident1, files2)
    assert (target / "manifest.json").exists()
    assert (target / "unresolved_images.jsonl").read_bytes() == files1["unresolved_images.jsonl"]
    with pytest.raises(ValueError, match="Immutable corpus version"):
        corpus.write_local(tmp_path, ident1, {**files1, "summary.json": b"conflict"})


def test_minio_publish_is_immutable_and_idempotent():
    store = FakeS3()
    _, files = corpus.build_files([], [], {"policy": {"splits_created": False}})
    target = corpus.publish_minio(store, "p2-dataset", "corpus-v1-xxx", files)
    assert target == "s3://p2-dataset/corpus/versions/corpus-v1-xxx/"
    count = len(store.puts)
    corpus.publish_minio(store, "p2-dataset", "corpus-v1-xxx", files)
    assert len(store.puts) == count
    with pytest.raises(ValueError, match="Conflicting published immutable"):
        corpus.publish_minio(store, "p2-dataset", "corpus-v1-xxx", {**files, "summary.json": b"changed"})


def test_inventory_drift_guard(tmp_path):
    inventory = {"trusted": {"images": {"count": 100},
                             "texts": {"distinct_games_with_usable_latest_description": 1,
                                       "historical_rows_total": 1, "partitions": []}}}
    path = tmp_path / "inventory.json"
    path.write_text(json.dumps(inventory), encoding="utf-8")
    with pytest.raises(ValueError, match="P1 sources changed"):
        corpus.validate_inventory(path, [{"game_id": 1}], [], {"historical_rows": 1, "partitions": []})


def test_full_corpus_build_keeps_text_and_images_unpaired(tmp_path):
    store = FakeS3()
    day = "2026-10-09"
    key, psha = add_partition(store, day, [{"id": 28, "description_clean": "Adventure"}])
    meta_a = add_image(store, "images/a.jpg", b"verified-image", game_id=28)
    meta_b = add_image(store, "images/b.jpg", b"unknown-image")
    prov = {"object_key": "images/a.jpg", "game_id": 28,
            "etag": meta_a["etag"], "sha256": corpus.digest(b"verified-image")}
    store.insert("provenance/images.jsonl", corpus.jsonl_bytes([prov]))
    index = {"_rows": {
        corpus.IMAGE_COLLECTION: {"a": meta_a, "b": meta_b},
        corpus.TEXT_COLLECTION: {
            "t": {"game_id": 28, "collection_date": day,
                  "trusted_object_key": key, "trusted_object_sha256": psha,
                  "trusted_row": 0,
                  "text_sha256": corpus.digest(b"Adventure")},
        },
    }}
    texts, images, summary = corpus.build_corpus(
        store, STORAGE, index, repo_root=tmp_path,
        decode_parquet=fake_decode, recover_backup=False)
    assert len(texts) == 1
    assert texts[0]["full_description_jina_status"] == "verified_metadata"
    assert len(images) == 2
    assert summary["image"]["images_without_verified_group"] == 1
    assert summary["image"]["images_with_verified_group_and_usable_text"] == 1
    assert summary["policy"]["text_image_pairs_created"] is False
    assert summary["policy"]["splits_created"] is False
    dataset_id, files = corpus.build_files(texts, images, summary)
    assert dataset_id.startswith("corpus-v1-")
    assert len(files["unresolved_images.jsonl"].splitlines()) == 1
    assert json.loads(files["manifest.json"])["semantic_pairs"] == 0


def test_same_backup_content_from_two_games_is_ambiguous(tmp_path):
    store = FakeS3()
    meta = add_image(store, "images/x.jpg", b"same-data")
    images, _ = corpus.load_trusted_images(store, BUCKET, {"x": meta}, {})
    backup = tmp_path / "rawg"
    (backup / "manifests").mkdir(parents=True)
    (backup / "images").mkdir()
    for name in ("one.jpg", "two.jpg"):
        (backup / "images" / name).write_bytes(b"same-data")
    rows = [
        {"local_path": "images/one.jpg", "sha256": corpus.digest(b"same-data"), "source_game_id": 28},
        {"local_path": "images/two.jpg", "sha256": corpus.digest(b"same-data"), "source_game_id": 29},
    ]
    (backup / "manifests" / "images.jsonl").write_bytes(corpus.jsonl_bytes(rows))
    result = corpus.recover_backup_image_provenance(
        store, BUCKET, images, backup, converter=lambda x: x)
    assert result["ambiguous_matches"] == 2
    assert result["new_image_groups_verified"] == 0
    assert images[0]["game_id"] is None
