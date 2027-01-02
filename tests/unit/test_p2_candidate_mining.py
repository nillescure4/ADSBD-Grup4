"""Task 05 isolated tests. No Jina weights, MinIO, Docker or real Chroma needed."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.p2.dataset_preparation import mine_pairs as mining


def vector(axis=0):
    arr = np.zeros(mining.DIMENSION, dtype=np.float32)
    arr[axis] = 1.0
    return arr


def fragment(name, text="Sample fragment", *, split="train", game=1, eligible=True):
    return {
        "fragment_id": name, "text_id": f"t{game}", "game_id": game,
        "group_id": f"game:{game}", "split": split,
        "text": text, "start_char": 0, "end_char": len(text),
        "fragment_sha256": mining.sha256(text.encode()),
        "eligible_for_pair_mining": eligible,
    }


def image(name, *, game=1):
    return {
        "image_id": name, "trusted_object_key": name,
        "trusted_object_sha256": "a" * 64, "game_id": game,
        "eligible_for_grouped_split": True,
    }


def groups():
    return {"train": [], "validation": [], "test": []}


def test_vector_checks_reject_nonunit_nonnumeric_nan():
    assert mining.validate_vectors(np.stack([vector()])).shape == (1, 1024)
    with pytest.raises(ValueError):
        mining.validate_vectors(np.zeros((1, 1024)))
    with pytest.raises(ValueError):
        mining.validate_vectors(np.full((1, 1024), np.nan))
    with pytest.raises(ValueError):
        mining.validate_vectors(np.ones((1, 512)))


def test_forward_ranking_similarity_and_reverse_reciprocity():
    images = [image("a", game=50), image("b", game=500)]
    texts = [fragment("fa", game=999), fragment("fb", game=998)]
    source_images = np.stack([vector(0), vector(1)])
    source_texts = np.stack([vector(0), vector(1)])
    all_rows, limited = mining.rank_candidates(images, source_images, texts, source_texts, top_k=2)
    assert len(all_rows) == 4
    assert len(limited) == 4
    assert {(r["image_id"], r["fragment_id"]) for r in all_rows if r["image_to_text_rank"] == 1} == {
        ("a", "fa"), ("b", "fb")}
    assert all(r["mutual_topk"] for r in all_rows)
    assert all("game_id" not in r for r in all_rows)
    assert all(r["cosine_similarity"] in {0.0, 1.0} for r in all_rows)


def test_game_ids_cannot_influence_ranking():
    ims = [image("i", game=100)]
    txt = [fragment("a", game=100), fragment("b", game=999)]
    all_rows, _ = mining.rank_candidates(ims, np.stack([vector(1)]), txt,
                                         np.stack([vector(0), vector(1)]), top_k=2)
    assert all_rows[0]["fragment_id"] == "b"
    ims[0]["game_id"] = 9999
    txt[0]["game_id"] = 9999
    reranked, _ = mining.rank_candidates(ims, np.stack([vector(1)]), txt,
                                          np.stack([vector(0), vector(1)]), top_k=2)
    assert all_rows == reranked


def test_cap_limits_reuse_without_discarding_topk_audit():
    ims = [image(str(i)) for i in range(4)]
    texts = [fragment("only")]
    all_rows, capped = mining.rank_candidates(ims, np.stack([vector()] * 4), texts,
                                              np.stack([vector()]), top_k=5,
                                              max_images_per_fragment=2)
    assert len(all_rows) == 4
    assert len(capped) == 2
    assert [r["image_id"] for r in capped] == ["0", "1"]


def test_empty_inputs_produce_no_candidates():
    all_rows, capped = mining.rank_candidates([], np.empty((0, 1024)),
                                               [fragment("a")], np.stack([vector()]))
    assert all_rows == capped == []


def test_tie_breaks_by_fragment_id_not_game_id():
    candidates, _ = mining.rank_candidates([image("im")], np.stack([vector()]),
                                            [fragment("a", game=900), fragment("b", game=1)],
                                            np.stack([vector(), vector()]), top_k=2)
    assert [r["fragment_id"] for r in candidates] == ["a", "b"]
    assert candidates[0]["top1_top2_margin"] == 0.0


def test_reject_unsorted_ids_and_mismatched_matrices():
    with pytest.raises(ValueError, match="sorted"):
        mining.rank_candidates([image("z"), image("a")], np.stack([vector(), vector()]),
                                [fragment("f")], np.stack([vector()]))
    with pytest.raises(ValueError, match="shapes"):
        mining.rank_candidates([image("i")], np.empty((0, 1024)),
                                [fragment("f")], np.stack([vector()]))


def test_reject_bad_ranking_params():
    with pytest.raises(ValueError, match="settings"):
        mining.rank_candidates([image("i")], np.stack([vector()]),
                                [fragment("f")], np.stack([vector()]), top_k=0)


class FakeCollection:
    def __init__(self, rows):
        self.rows = rows

    def count(self):
        return len(self.rows)

    def get(self, *, offset, limit, include):
        batch = self.rows[offset:offset+limit]
        return {"ids": [r[0] for r in batch], "metadatas": [r[1] for r in batch],
                "embeddings": np.stack([r[2] for r in batch]) if batch else np.empty((0,1024))}


def ch_meta(key):
    return {"asset_id": key, "trusted_object_key": key, "trusted_object_sha256": "a"*64,
            "model_id": mining.MODEL_ID, "model_revision": mining.MODEL_REVISION,
            "dimension": 1024, "normalization": "L2"}


def test_read_only_chroma_vectors_validate_source_and_hash():
    ims = groups()
    ims["train"] = [image("im0")]
    results, digest = mining.load_image_vectors(Path("unused"), ims,
                                                 collection=FakeCollection([("id0", ch_meta("im0"), vector())]))
    assert list(results) == ["im0"]
    assert len(digest) == 64
    corrupt = ch_meta("im0")
    corrupt["trusted_object_sha256"] = "b"*64
    with pytest.raises(ValueError, match="stale"):
        mining.load_image_vectors(Path("unused"), ims,
                                  collection=FakeCollection([("id0", corrupt, vector())]))


def test_read_only_chroma_rejects_missing_image():
    ims = groups()
    ims["train"] = [image("im0")]
    with pytest.raises(ValueError, match="Expected 1 image vectors"):
        mining.load_image_vectors(Path("unused"), ims, collection=FakeCollection([]))


class MockEncoder:
    dimension = 1024
    calls = []

    def __init__(self, device):
        self.device = device

    def encode(self, texts, query=False):
        self.calls.append((list(texts), query))
        return [vector(0 if t == "one" else 1).tolist() for t in texts]


def test_cache_resume_avoids_reloading_teacher(tmp_path):
    fragments = groups()
    fragments["train"] = [fragment("f1", "one"), fragment("f2", "two")]
    source = {"fragments_id": "fragments-v1-1234567890123456", "split_id": "split-v1-1234567890123456"}
    MockEncoder.calls = []
    first, cache, counts = mining.read_or_embed_fragments(
        fragments, source, cache_root=tmp_path, batch_size=1, device="cpu", encoder_factory=MockEncoder)
    assert counts["encoded_fragments"] == 2
    assert counts["computed_batches"] == 2
    assert all(call[1] is False for call in MockEncoder.calls)
    MockEncoder.calls = []
    second, cache2, counts = mining.read_or_embed_fragments(
        fragments, source, cache_root=tmp_path, batch_size=1, device="cpu", encoder_factory=MockEncoder)
    assert counts["resumed_batches"] == 2
    assert counts["encoded_fragments"] == 0
    assert MockEncoder.calls == []
    assert cache == cache2
    np.testing.assert_array_equal(first["train"], second["train"])


def test_modified_cache_batch_fails_loudly(tmp_path):
    fragments = groups()
    fragments["train"] = [fragment("f1", "one")]
    source = {"fragments_id": "frag", "split_id": "split"}
    _, folder, _ = mining.read_or_embed_fragments(fragments, source, cache_root=tmp_path,
                                                   batch_size=1, device="cpu", encoder_factory=MockEncoder)
    cache_file = next(folder.glob("train/*.npz"))
    cache_file.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt embedding batch"):
        mining.read_or_embed_fragments(fragments, source, cache_root=tmp_path,
                                       batch_size=1, device="cpu", encoder_factory=MockEncoder)


def test_cache_identity_changes_for_text_or_device(tmp_path):
    source = {"fragments_id": "frag", "split_id": "split"}
    a = groups(); a["train"] = [fragment("f", "one")]
    b = groups(); b["train"] = [fragment("f", "two")]
    path_a, _ = mining.cache_root_for(tmp_path, source, a, 8, "cpu")
    path_b, _ = mining.cache_root_for(tmp_path, source, b, 8, "cpu")
    path_c, _ = mining.cache_root_for(tmp_path, source, a, 8, "cuda")
    assert len({path_a, path_b, path_c}) == 3


def test_candidate_file_manifest_is_deterministic(tmp_path):
    f = groups(); im = groups(); txt = {}; vecs = {}
    f["train"] = [fragment("f1", "one")]
    im["train"] = [image("im1", game=3)]
    for name in mining.SPLITS:
        txt[name] = np.stack([vector()]) if name == "train" else np.empty((0, 1024), np.float32)
    vecs["im1"] = vector()
    provenance = {"fragments_id": "frag", "split_id": "split"}
    x, files1, summary = mining.assemble_candidate_files(
        f, im, txt, vecs, provenance, image_vector_sha256="f"*64, cache_folder=tmp_path)
    y, files2, _ = mining.assemble_candidate_files(
        f, im, txt, vecs, provenance, image_vector_sha256="f"*64, cache_folder=tmp_path)
    assert x == y and files1 == files2
    assert summary["splits"]["train"]["topk_candidates"] == 1
    assert summary["policy"]["test_candidates_are_not_ground_truth"] is True
    out = mining.write_version(tmp_path, x, files1)
    mining.write_version(tmp_path, x, files1)
    assert (out / "train_candidates.jsonl").exists()
    (out / "train_candidates.jsonl").write_text("modified")
    with pytest.raises(ValueError, match="Immutable candidate"):
        mining.write_version(tmp_path, x, files1)


def test_select_version_requires_unambiguous_root(tmp_path):
    with pytest.raises(ValueError, match="Expected exactly one"):
        mining.select_version(None, tmp_path, "fragments-v1-*", "fragments")


def test_verify_files_catches_tampering(tmp_path):
    folder = tmp_path / "fragments-v1-0000000000000000"
    folder.mkdir()
    (folder / "train_fragments.jsonl").write_bytes(b"hello")
    manifest = {"schema_version": 1, "fragments_id": folder.name, "positive_pairs": 0,
                "files": {"train_fragments.jsonl": {"bytes": 5, "sha256": "a"*64}}}
    (folder / "manifest.json").write_bytes(mining.canonical_json(manifest))
    with pytest.raises(ValueError, match="Corrupt"):
        mining.verify_files(folder, folder.name, "fragments_id", mining.FRAGMENTS_RE,
                            {"train_fragments.jsonl"})


def test_no_teacher_required_for_empty_fragments(tmp_path):
    sources = groups()
    source = {"fragments_id": "frag", "split_id": "split"}
    data, _, stats = mining.read_or_embed_fragments(sources, source, cache_root=tmp_path,
                                                    batch_size=3, device="cpu",
                                                    encoder_factory=lambda _: 1/0)
    assert stats["encoded_fragments"] == 0
    assert all(array.shape == (0, 1024) for array in data.values())


def test_read_real_format_split_and_fragment_manifests(tmp_path):
    split_dir = tmp_path / "split-v1-aaaaaaaaaaaaaaaa"
    fragment_dir = tmp_path / "fragments-v1-bbbbbbbbbbbbbbbb"
    split_dir.mkdir(); fragment_dir.mkdir()
    split_artifacts = {}
    fragment_artifacts = {}
    for name in mining.SPLITS:
        description = "The ancient forest has mysterious creatures."
        text = {"text_id": "t1", "description_clean": description} if name == "train" else None
        split_artifacts[f"{name}_texts.jsonl"] = mining.jsonl([text] if text else [])
        split_artifacts[f"{name}_images.jsonl"] = mining.jsonl([image("im1")] if name == "train" else [])
        fragment_artifacts[f"{name}_fragments.jsonl"] = mining.jsonl([
            fragment("f1", description)
        ] if name == "train" else [])
    split_artifacts["group_assignments.jsonl"] = mining.jsonl([])
    split_artifacts["summary.json"] = mining.canonical_json({"splits": {
        "train": {"images": 1}, "validation": {"images": 0}, "test": {"images": 0}}})
    for name, blob in split_artifacts.items():
        (split_dir / name).write_bytes(blob)
    split_manifest = {
        "schema_version": 1, "split_id": split_dir.name, "positive_pairs": 0,
        "files": {name: {"bytes": len(blob), "sha256": mining.sha256(blob)}
                  for name, blob in split_artifacts.items()},
    }
    split_manifest_bytes = mining.canonical_json(split_manifest)
    (split_dir / "manifest.json").write_bytes(split_manifest_bytes)
    fragment_artifacts["summary.json"] = mining.canonical_json({"splits": {
        "train": {"fragments": 1, "eligible_for_pair_mining": 1},
        "validation": {"fragments": 0, "eligible_for_pair_mining": 0},
        "test": {"fragments": 0, "eligible_for_pair_mining": 0}}})
    for name, blob in fragment_artifacts.items():
        (fragment_dir / name).write_bytes(blob)
    frag_manifest = {
        "schema_version": 1, "fragments_id": fragment_dir.name, "positive_pairs": 0,
        "source_split_id": split_dir.name,
        "source_split_manifest_sha256": mining.sha256(split_manifest_bytes),
        "tokenizer": {"tokenizer_sha256": "0" * 64},
        "files": {name: {"bytes": len(blob), "sha256": mining.sha256(blob)}
                  for name, blob in fragment_artifacts.items()},
    }
    (fragment_dir / "manifest.json").write_bytes(mining.canonical_json(frag_manifest))
    fr, ims, source = mining.load_sources(fragment_dir, split_dir)
    assert len(fr["train"]) == 1 and len(ims["train"]) == 1
    assert source["split_id"] == split_dir.name
    # An edited fragment or changed source split cannot silently enter candidate mining.
    (fragment_dir / "train_fragments.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="Corrupt"):
        mining.load_sources(fragment_dir, split_dir)
