"""Offline unit tests for Task 04 sentence-aware, tokenizer-bounded fragments."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re

import pytest

from src.p2.dataset_preparation import chunk_texts as chunks
from src.p2.dataset_preparation import split_corpus as splitlib


def count(text: str) -> int:
    """Predictable fake tokenizer counting word/punctuation units plus 2 special tokens."""
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)) + 2


def metadata():
    return {"model_id": "fake/student", "requested_revision": "fixed",
            "resolved_revision": "abcdef", "tokenizer_sha256": "a" * 64,
            "tokenizer_class": "FakeTokenizer", "model_max_length": 77}


def source_text(gid: int, value: str):
    return {"game_id": gid, "group_id": f"game:{gid}",
            "text_id": f"rawg:{gid}:2026-10-09", "collection_date": "2026-10-09",
            "description_clean": value, "description_sha256": chunks.sha256(value.encode("utf-8"))}


def fake_split_manifest():
    return {"split_id": "split-v1-0000000000000001", "schema_version": 1,
            "positive_pairs": 0, "source_corpus_id": "corpus-v1-1111111111111111"}


def fragment_files(texts, *, max_tokens=22, target_tokens=14, min_tokens=4):
    return chunks.create_fragment_files(
        fake_split_manifest(), "f" * 64, texts, count,
        tokenizer_metadata=metadata(), max_tokens=max_tokens,
        target_tokens=target_tokens, min_tokens=min_tokens,
    )


def file_rows(files, split):
    return chunks.load_jsonl(files[f"{split}_fragments.jsonl"], split)


def assert_exact_coverage(source, result):
    observed = [0] * len(source)
    for start, end, tokens in result:
        assert source[start:end].strip() == source[start:end]
        assert count(source[start:end]) == tokens
        for i in range(start, end):
            if not source[i].isspace():
                observed[i] += 1
    assert all(value == 1 for i, value in enumerate(observed) if not source[i].isspace())


def test_description_creates_multiple_fragments_preserving_offsets():
    description = ("Explore a forgotten castle and discover lost artifacts. "
                   "Solve a difficult puzzle with mysterious symbols. "
                   "Battle dangerous monsters and protect your companions. "
                   "Travel across valleys and peaceful lakes. "
                   "Collect precious resources to craft new equipment.")
    spans = chunks.chunk_description(description, count, max_tokens=15,
                                     target_tokens=12, min_tokens=4)
    assert len(spans) > 1
    assert max(tokens for _, _, tokens in spans) <= 15
    assert_exact_coverage(description, spans)


def test_only_one_fragment_for_short_description():
    text = "Explore the forest and find hidden treasures."
    assert chunks.chunk_description(text, count, max_tokens=77) == [(0, len(text), count(text))]


def test_paragraphs_and_unicode_are_verbatim():
    source = "  El héroe encontró un dragón. ¿Y ahora qué?  \n\n  Ça va très bien!  "
    spans = chunks.chunk_description(source, count, max_tokens=20, target_tokens=12)
    assert len(spans) >= 2
    assert_exact_coverage(source, spans)
    assert any("héroe" in source[start:end] for start, end, _ in spans)


def test_long_sentence_splits_at_word_boundaries():
    source = " ".join(f"level{i}" for i in range(120)) + "."
    spans = chunks.chunk_description(source, count, max_tokens=17, target_tokens=12)
    assert len(spans) >= 8
    assert_exact_coverage(source, spans)


def test_overlong_unbroken_string_is_not_truncated():
    source = "x" * 850
    def long_counter(text):
        return len(text) + 2
    spans = chunks.chunk_description(source, long_counter, max_tokens=32,
                                     target_tokens=20, min_tokens=4)
    assert len(spans) > 20
    assert "".join(source[a:b] for a, b, _ in spans) == source
    assert all(n <= 32 for _, _, n in spans)


def test_common_abbreviations_are_not_forced_into_sentence_boundaries():
    source = "Dr. Ada explores a lost world. Then she finds an ancient key."
    sentences = chunks.sentence_spans(source)
    assert len(sentences) == 1
    assert len(sentences[0]) == 2
    assert source[sentences[0][0][0]:sentences[0][0][1]].startswith("Dr. Ada")


def test_multi_fragment_games_and_split_metadata_are_preserved():
    source = "Explore a deep labyrinth and solve puzzles. " * 11
    texts = {"train": [source_text(1, source)],
             "validation": [source_text(2, "Enjoy a quiet farm with friends.")],
             "test": [source_text(3, "Jump over obstacles and collect rewards.")]}
    version, files, summary = fragment_files(texts)
    train = file_rows(files, "train")
    assert len(train) > 1
    assert summary["total_source_descriptions"] == 3
    assert summary["total_fragments"] > 3
    assert summary["splits"]["train"]["games_with_multiple_fragments"] == 1
    assert {row["text_id"] for row in train} == {"rawg:1:2026-10-09"}
    assert {row["game_id"] for row in train} == {1}
    assert all(row["split"] == "train" and row["group_id"] == "game:1" for row in train)
    assert all("positive_text_id" not in row and "image_id" not in row for row in train)
    assert json.loads(files["manifest.json"])["positive_pairs"] == 0
    assert version.startswith("fragments-v1-")


def test_short_fragments_are_retained_but_not_eligible():
    texts = {"train": [source_text(1, "Hi!")], "validation": [], "test": []}
    _, files, summary = fragment_files(texts, min_tokens=8)
    fragment = file_rows(files, "train")[0]
    assert fragment["text"] == "Hi!"
    assert not fragment["eligible_for_pair_mining"]
    assert "too_short" in fragment["ineligibility_reasons"]
    assert summary["splits"]["train"]["too_short"] == 1


def test_identical_normalized_fragments_cross_split_are_flagged_but_retained():
    phrase = "Gather resources to survive."
    texts = {"train": [source_text(1, phrase)],
             "validation": [source_text(2, "GATHER   resources to survive.")],
             "test": [source_text(3, "Discover a magical village.")]}
    _, files, summary = fragment_files(texts)
    assert summary["cross_split_duplicate_normalized_texts"] == 1
    assert len(chunks.load_jsonl(files["cross_split_duplicates.jsonl"], "cross")) == 1
    for name in ("train", "validation"):
        row = file_rows(files, name)[0]
        assert not row["eligible_for_pair_mining"]
        assert "normalized_duplicate_across_splits" in row["ineligibility_reasons"]
    assert file_rows(files, "test")[0]["eligible_for_pair_mining"]


def test_duplicates_within_same_split_are_not_leakage_across_splits():
    value = "Enjoy endless adventures in the open wilderness."
    texts = {"train": [source_text(1, value), source_text(2, value)],
             "validation": [], "test": []}
    _, _, summary = fragment_files(texts)
    assert summary["cross_split_duplicate_normalized_texts"] == 0


def test_reproducibility_and_budget_changes_version():
    texts = {"train": [source_text(1, "Explore the deep desert and find a hidden oasis. " * 8)],
             "validation": [], "test": []}
    id1, files1, summary1 = fragment_files(texts, max_tokens=20)
    id2, files2, summary2 = fragment_files(texts, max_tokens=20)
    assert (id1, files1, summary1) == (id2, files2, summary2)
    other_id, _, _ = fragment_files(texts, max_tokens=22)
    assert id1 != other_id


def test_token_budget_validation():
    with pytest.raises(ValueError, match="3 <="):
        chunks.chunk_description("Anything", count, max_tokens=8, target_tokens=10)
    with pytest.raises(ValueError, match="3 <="):
        fragment_files({"train": [], "validation": [], "test": []},
                       max_tokens=7, target_tokens=8)


def test_no_cross_split_game_duplication_in_inmemory_builder():
    texts = {"train": [source_text(1, "Explore a cave.")],
             "validation": [source_text(1, "Discover a lake.")], "test": []}
    with pytest.raises(ValueError, match="Duplicate or invalid source"):
        fragment_files(texts)


def make_realistic_fake_split(tmp_path: Path):
    source = {"dataset_id": "corpus-v1-1111111111111111", "schema_version": 1}
    descriptions = [source_text(i, f"Explore the lush forest of region {i}. " * 8) for i in range(1, 21)]
    sid, files, _ = splitlib.create_split_files(
        source, "a" * 64, descriptions, [], seed=42)
    split_dir = tmp_path / "splits" / sid
    split_dir.mkdir(parents=True)
    for name, value in files.items():
        (split_dir / name).write_bytes(value)
    return split_dir


def test_read_verified_split_and_cli_selection(tmp_path):
    directory = make_realistic_fake_split(tmp_path)
    assert chunks.resolve_split(None, directory.parent) == directory
    manifest, texts, manifest_sha = chunks.read_verified_split(directory)
    assert manifest["split_id"] == directory.name
    assert sum(map(len, texts.values())) == 20
    assert len(manifest_sha) == 64
    (directory / "test_texts.jsonl").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity check"):
        chunks.read_verified_split(directory)


def test_unambiguous_split_resolution(tmp_path):
    with pytest.raises(ValueError, match="--split-dir"):
        chunks.resolve_split(None, tmp_path)
    first = make_realistic_fake_split(tmp_path)
    second = first.parent / "split-v1-3333333333333333"
    second.mkdir()
    (second / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="--split-dir"):
        chunks.resolve_split(None, first.parent)
    assert chunks.resolve_split(first, first.parent) == first


def test_immutable_output_reuse_rejects_conflict(tmp_path):
    texts = {"train": [source_text(1, "Explore a distant kingdom.")],
             "validation": [], "test": []}
    ident, files, _ = fragment_files(texts)
    assert chunks.write_local(tmp_path, ident, files) == chunks.write_local(tmp_path, ident, files)
    with pytest.raises(ValueError, match="Immutable"):
        chunks.write_local(tmp_path, ident, {**files, "summary.json": b"conflict"})


def test_cli_offline_with_stub_tokenizer(tmp_path, monkeypatch, capsys):
    directory = make_realistic_fake_split(tmp_path)

    class StubTokenizer:
        model_max_length = 77
        def encode(self, text, *, add_special_tokens, truncation):
            assert add_special_tokens and truncation is False
            return list(range(count(text)))

    monkeypatch.setattr(chunks, "load_student_tokenizer", lambda *_: (StubTokenizer(), metadata()))
    code = chunks.main(["--split-dir", str(directory), "--output-root", str(tmp_path / "out")])
    assert code == 0
    assert "VERBATIM TEXT FRAGMENTS" in capsys.readouterr().out
    assert len(list((tmp_path / "out").glob("fragments-v1-*"))) == 1


def test_cli_rejects_student_token_limit(tmp_path, monkeypatch, capsys):
    directory = make_realistic_fake_split(tmp_path)
    class StubTokenizer:
        model_max_length = 64
    monkeypatch.setattr(chunks, "load_student_tokenizer", lambda *_: (StubTokenizer(), metadata()))
    assert chunks.main(["--split-dir", str(directory), "--output-root", str(tmp_path / "out")]) == 2
    assert "exceeds tokenizer limit" in capsys.readouterr().err
