"""Task 04: reproducible source-exact text fragments from Task 03 grouped splits.

Reads only a versioned Task 03 split. Does not read MinIO, create positive
image/text pairs, or infer game associations from metadata. Uses the STUDENT
model's tokenizer solely to bound text lengths (no model weights needed).

Usage: python -m src.p2.dataset_preparation.chunk_texts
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
import unicodedata
from typing import Any, Callable

from src.p2.dataset_preparation import split_corpus as splitlib

SCHEMA_VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SPLITS_ROOT = PROJECT_ROOT / "data" / "p2" / "dataset_preparation" / "splits"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "p2" / "dataset_preparation" / "fragments"
SPLITS = ("train", "validation", "test")
SPLIT_VERSION_RE = re.compile(r"split-v1-[0-9a-f]{16}\Z")
BOUNDARY_RE = re.compile(r"[.!?]+[\"'”’\)\]]*(?=\s|$)")
PARAGRAPH_BREAK_RE = re.compile(r"\r?\n+")
WORD_RE = re.compile(r"\S+")
ABBREVIATIONS = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc",
    "e.g", "i.e", "fig", "no", "vol", "inc", "ltd",
})


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(data: Any) -> bytes:
    return splitlib.canonical_json(data)


def jsonl(rows: list[dict[str, Any]]) -> bytes:
    return splitlib.jsonl(rows)


def load_jsonl(data: bytes, filename: str) -> list[dict[str, Any]]:
    return splitlib.load_jsonl(data, filename)


def resolve_split(split_dir: Path | None, splits_root: Path) -> Path:
    if split_dir is not None:
        resolved = split_dir.resolve()
        if not (resolved / "manifest.json").is_file():
            raise FileNotFoundError(f"Task 03 manifest not found: {resolved / 'manifest.json'}")
        return resolved
    choices = sorted(path for path in splits_root.glob("split-v1-*")
                     if path.is_dir() and (path / "manifest.json").is_file())
    if len(choices) != 1:
        raise ValueError(f"Expected exactly one Task 03 split under {splits_root}; found {len(choices)}. "
                         "Use --split-dir PATH to select a version explicitly.")
    return choices[0]


def read_verified_split(split_dir: Path) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], str]:
    manifest_bytes = (split_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    sid = manifest.get("split_id")
    if (not isinstance(sid, str) or not SPLIT_VERSION_RE.fullmatch(sid)
        or sid != split_dir.name or manifest.get("schema_version") != 1
        or manifest.get("positive_pairs") != 0):
        raise ValueError("Expected an unpaired Task 03 split-v1 directory with a matching manifest")
    files = manifest.get("files")
    needed = {f"{name}_{kind}.jsonl" for name in SPLITS for kind in ("texts", "images")}
    needed |= {"summary.json", "group_assignments.jsonl", "excluded_images.jsonl"}
    if not isinstance(files, dict) or not needed.issubset(files):
        raise ValueError("Missing Task 03 files in manifest")
    verified = {}
    for name, metadata in files.items():
        if not isinstance(name, str) or Path(name).name != name or name == "manifest.json":
            raise ValueError(f"Unsafe Task 03 file name: {name!r}")
        if not isinstance(metadata, dict):
            raise ValueError(f"Invalid Task 03 manifest entry: {name}")
        body = (split_dir / name).read_bytes()
        if len(body) != metadata.get("bytes") or sha256(body) != metadata.get("sha256"):
            raise ValueError(f"Task 03 integrity check failed for {name}")
        verified[name] = body
    texts = {name: load_jsonl(verified[f"{name}_texts.jsonl"], f"{name}_texts.jsonl")
             for name in SPLITS}
    assignments = load_jsonl(verified["group_assignments.jsonl"], "group_assignments.jsonl")
    group_to_split = {}
    for assignment in assignments:
        group_id = assignment.get("group_id")
        partition = assignment.get("split")
        if not isinstance(group_id, str) or group_id in group_to_split or partition not in SPLITS:
            raise ValueError("Invalid or duplicated game group assignment")
        group_to_split[group_id] = partition
    seen_text_ids = set()
    seen_games = set()
    for name, rows in texts.items():
        for row in rows:
            game_id = row.get("game_id")
            group_id = row.get("group_id")
            text_id = row.get("text_id")
            source = row.get("description_clean")
            if (type(game_id) is not int or game_id <= 0 or group_id != f"game:{game_id}"
                or group_to_split.get(group_id) != name or not isinstance(text_id, str)
                or not text_id or not isinstance(source, str) or not source.strip()
                or row.get("description_sha256") != sha256(source.encode("utf-8"))):
                raise ValueError(f"Invalid split description or assignment: {text_id}")
            if text_id in seen_text_ids or game_id in seen_games:
                raise ValueError(f"Text or game appears more than once across splits: {text_id}")
            seen_text_ids.add(text_id)
            seen_games.add(game_id)
    input_summary = json.loads(verified["summary.json"])
    for name in SPLITS:
        expected = input_summary.get("splits", {}).get(name, {}).get("texts")
        if expected != len(texts[name]):
            raise ValueError(f"Task 03 text summary mismatch in {name}")
    return manifest, texts, sha256(manifest_bytes)


def trim_span(source: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and source[start].isspace():
        start += 1
    while end > start and source[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def sentence_spans(source: str) -> list[list[tuple[int, int]]]:
    """Return paragraphs of verbatim sentence offsets; no paraphrasing or rewriting."""
    paragraphs = []
    paragraph_start = 0
    boundaries = list(PARAGRAPH_BREAK_RE.finditer(source))
    ranges = []
    for boundary in boundaries:
        ranges.append((paragraph_start, boundary.start()))
        paragraph_start = boundary.end()
    ranges.append((paragraph_start, len(source)))
    for start, end in ranges:
        paragraph = source[start:end]
        if not paragraph.strip():
            continue
        spans = []
        cursor = start
        for match in BOUNDARY_RE.finditer(paragraph):
            boundary_end = start + match.end()
            punct = match.group(0)
            if punct.startswith(".") and not punct.startswith(".."):
                before = source[start:start + match.start()]
                word_match = re.search(r"([\w.]+)$", before, flags=re.UNICODE)
                word = word_match.group(1).rstrip(".").casefold() if word_match else ""
                if word in ABBREVIATIONS or (len(word) == 1 and word.isalpha()):
                    continue
            item = trim_span(source, cursor, boundary_end)
            if item is not None:
                spans.append(item)
            cursor = boundary_end
        tail = trim_span(source, cursor, end)
        if tail is not None:
            spans.append(tail)
        if spans:
            paragraphs.append(spans)
    return paragraphs


def split_overlong_sentence(source: str, span: tuple[int, int], count: Callable[[str], int],
                            max_tokens: int) -> list[tuple[int, int]]:
    """Split long sentences at word boundaries, or chars for a huge unbroken token."""
    start, end = span
    if count(source[start:end]) <= max_tokens:
        return [span]
    words = [(start + match.start(), start + match.end())
             for match in WORD_RE.finditer(source[start:end])]
    result = []
    index = 0
    while index < len(words):
        word_start, word_end = words[index]
        if count(source[word_start:word_end]) > max_tokens:
            # Never silently truncate; exact substrings even for an oversized URL/word.
            char_cursor = word_start
            while char_cursor < word_end:
                low, high, best = char_cursor + 1, word_end, None
                while low <= high:
                    mid = (low + high) // 2
                    if count(source[char_cursor:mid]) <= max_tokens:
                        best = mid
                        low = mid + 1
                    else:
                        high = mid - 1
                if best is None:
                    raise ValueError(f"One character exceeds the tokenizer budget at offset {char_cursor}")
                result.append((char_cursor, best))
                char_cursor = best
            index += 1
            continue
        low, high, best_index = index + 1, len(words), index + 1
        while low <= high:
            mid = (low + high) // 2
            if count(source[word_start:words[mid - 1][1]]) <= max_tokens:
                best_index = mid
                low = mid + 1
            else:
                high = mid - 1
        result.append((word_start, words[best_index - 1][1]))
        index = best_index
    return result


def chunk_description(source: str, count: Callable[[str], int], *,
                      max_tokens: int = 77, target_tokens: int = 55,
                      min_tokens: int = 10) -> list[tuple[int, int, int]]:
    """Greedy sentence-aware non-overlapping chunks; return (start, end, tokens)."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Description cannot be empty")
    if not (3 <= min_tokens <= target_tokens <= max_tokens):
        raise ValueError("Require 3 <= min_tokens <= target_tokens <= max_tokens")
    result = []
    for paragraph in sentence_spans(source):
        units = []
        for sentence in paragraph:
            units.extend(split_overlong_sentence(source, sentence, count, max_tokens))
        if not units:
            continue
        current_start, current_end = units[0]
        block = []
        for new_start, new_end in units[1:]:
            if (count(source[current_start:current_end]) >= target_tokens
                or count(source[current_start:new_end]) > max_tokens):
                block.append((current_start, current_end))
                current_start = new_start
            current_end = new_end
        block.append((current_start, current_end))
        if len(block) > 1:
            prev_start, prev_end = block[-2]
            tail_start, tail_end = block[-1]
            if (count(source[tail_start:tail_end]) < min_tokens
                and count(source[prev_start:tail_end]) <= max_tokens):
                block[-2:] = [(prev_start, tail_end)]
        result.extend((start, end, count(source[start:end])) for start, end in block)
    if not result:
        raise ValueError("Description produced no fragments")
    for start, end, tokens in result:
        if not (0 <= start < end <= len(source) and tokens <= max_tokens):
            raise AssertionError("Invalid or oversized fragment")
    # Every non-whitespace source character belongs to exactly one fragment.
    coverage = bytearray(len(source))
    for start, end, _ in result:
        for idx in range(start, end):
            if not source[idx].isspace():
                if coverage[idx]:
                    raise AssertionError("Overlapping source fragments")
                coverage[idx] = 1
    if any(not source[idx].isspace() and not coverage[idx] for idx in range(len(source))):
        raise AssertionError("Source text lost during fragmentation")
    return result


def normalize_fragment(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def create_fragment_files(source_manifest: dict[str, Any], source_manifest_sha256: str,
                          texts_by_split: dict[str, list[dict[str, Any]]],
                          count: Callable[[str], int], *, tokenizer_metadata: dict[str, Any],
                          max_tokens: int = 77, target_tokens: int = 55,
                          min_tokens: int = 10) -> tuple[str, dict[str, bytes], dict[str, Any]]:
    if not (3 <= min_tokens <= target_tokens <= max_tokens):
        raise ValueError("Require 3 <= min_tokens <= target_tokens <= max_tokens")
    if (not isinstance(source_manifest_sha256, str) or len(source_manifest_sha256) != 64
        or not isinstance(tokenizer_metadata.get("tokenizer_sha256"), str)
        or len(tokenizer_metadata["tokenizer_sha256"]) != 64):
        raise ValueError("Missing source or tokenizer identity hashes")
    chunks: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLITS}
    game_counts = []
    seen_text_ids = set()
    seen_game_ids = set()
    for name in SPLITS:
        for source_row in sorted(texts_by_split[name], key=lambda row: row["text_id"]):
            source_text = source_row["description_clean"]
            text_id, game_id, group_id = (source_row["text_id"], source_row["game_id"], source_row["group_id"])
            if (text_id in seen_text_ids or game_id in seen_game_ids
                or group_id != f"game:{game_id}"
                or source_row.get("description_sha256") != sha256(source_text.encode("utf-8"))):
                raise ValueError(f"Duplicate or invalid source text: {text_id}")
            seen_text_ids.add(text_id)
            seen_game_ids.add(game_id)
            spans = chunk_description(source_text, count, max_tokens=max_tokens,
                                      target_tokens=target_tokens, min_tokens=min_tokens)
            for ordinal, (start, end, token_count) in enumerate(spans):
                value = source_text[start:end]
                fragment_sha = sha256(value.encode("utf-8"))
                identity = f"{text_id}|{start}|{end}|{fragment_sha}"
                chunks[name].append({
                    "fragment_id": f"fragment:{sha256(identity.encode('utf-8'))[:24]}",
                    "split": name,
                    "text_id": text_id,
                    "game_id": game_id,
                    "group_id": group_id,
                    "collection_date": source_row.get("collection_date"),
                    "description_sha256": source_row["description_sha256"],
                    "ordinal": ordinal,
                    "start_char": start,
                    "end_char": end,
                    "text": value,
                    "fragment_sha256": fragment_sha,
                    "token_count_including_special": token_count,
                    "eligible_for_pair_mining": token_count >= min_tokens,
                    "ineligibility_reasons": [] if token_count >= min_tokens else ["too_short"],
                })
            game_counts.append({"split": name, "game_id": game_id, "text_id": text_id,
                                "fragments": len(spans), "short_fragments": sum(n < min_tokens for _, _, n in spans)})
    # Strictly prevent duplicate normalized fragments from crossing split boundaries.
    hashes: dict[str, set[str]] = defaultdict(set)
    locations: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for name in SPLITS:
        for index, row in enumerate(chunks[name]):
            norm_hash = sha256(normalize_fragment(row["text"]).encode("utf-8"))
            locations[norm_hash].append((name, index))
            hashes[norm_hash].add(name)
    cross_duplicates = []
    for norm_hash, occurrences in sorted(locations.items()):
        involved_splits = hashes[norm_hash]
        if len(involved_splits) < 2:
            continue
        cross_duplicates.append({"normalized_fragment_sha256": norm_hash,
                                 "splits": sorted(involved_splits),
                                 "fragment_ids": [chunks[name][i]["fragment_id"] for name, i in occurrences]})
        for name, index in occurrences:
            row = chunks[name][index]
            row["eligible_for_pair_mining"] = False
            row["ineligibility_reasons"].append("normalized_duplicate_across_splits")
    payload = {}
    split_stats = {}
    games_with_multiple = {row["game_id"] for row in game_counts if row["fragments"] > 1}
    for name in SPLITS:
        rows = chunks[name]
        rows.sort(key=lambda row: (row["game_id"], row["ordinal"]))
        payload[f"{name}_fragments.jsonl"] = jsonl(rows)
        distribution = Counter(row["token_count_including_special"] for row in rows)
        split_stats[name] = {
            "source_descriptions": len(texts_by_split[name]),
            "fragments": len(rows),
            "eligible_for_pair_mining": sum(row["eligible_for_pair_mining"] for row in rows),
            "too_short": sum("too_short" in row["ineligibility_reasons"] for row in rows),
            "flagged_cross_split_duplicate_fragments": sum(
                "normalized_duplicate_across_splits" in row["ineligibility_reasons"] for row in rows),
            "min_token_count": min(distribution, default=0),
            "max_token_count": max(distribution, default=0),
            "mean_tokens": round(sum(n * amount for n, amount in distribution.items()) / max(len(rows), 1), 2),
            "games_with_multiple_fragments": len({row["game_id"] for row in rows
                                                  if row["game_id"] in games_with_multiple}),
        }
    game_counts.sort(key=lambda row: (SPLITS.index(row["split"]), row["game_id"]))
    payload["game_fragment_counts.jsonl"] = jsonl(game_counts)
    payload["cross_split_duplicates.jsonl"] = jsonl(cross_duplicates)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "source_split_id": source_manifest["split_id"],
        "source_split_manifest_sha256": source_manifest_sha256,
        "student_tokenizer": tokenizer_metadata,
        "max_tokens_including_special": max_tokens,
        "target_tokens_including_special": target_tokens,
        "min_tokens_for_pair_mining_including_special": min_tokens,
        "splits": split_stats,
        "total_source_descriptions": sum(len(v) for v in texts_by_split.values()),
        "total_fragments": sum(len(v) for v in chunks.values()),
        "cross_split_duplicate_normalized_texts": len(cross_duplicates),
        "policy": {
            "source": "Task 03 train/validation/test text manifests",
            "fragment_text": "exact source substring with Python Unicode character offsets",
            "segmentation": "paragraph/sentence-aware with token-budget word fallback; no overlap",
            "truncation": False,
            "special_tokens_counted": True,
            "game_ids_for_positive_pair_labels": False,
            "semantic_pairs_created": False,
            "embeddings_generated": False,
            "short_or_cross_split_duplicate_fragments": "retained but ineligible for pair mining",
        },
    }
    payload["summary.json"] = canonical_json(summary)
    identity = {"schema_version": SCHEMA_VERSION,
                "source_split_id": source_manifest["split_id"],
                "source_split_manifest_sha256": source_manifest_sha256,
                "tokenizer": tokenizer_metadata,
                "budget": {"max": max_tokens, "target": target_tokens, "min": min_tokens},
                "files": {name: sha256(value) for name, value in sorted(payload.items())}}
    version_id = f"fragments-v{SCHEMA_VERSION}-{sha256(canonical_json(identity))[:16]}"
    output_manifest = {
        "fragments_id": version_id,
        "schema_version": SCHEMA_VERSION,
        "source_split_id": source_manifest["split_id"],
        "source_split_manifest_sha256": source_manifest_sha256,
        "tokenizer": tokenizer_metadata,
        "files": {name: {"bytes": len(value), "sha256": sha256(value)}
                  for name, value in sorted(payload.items())},
        "immutable": True,
        "positive_pairs": 0,
    }
    payload["manifest.json"] = canonical_json(output_manifest)
    return version_id, payload, summary


def write_local(output_root: Path, version_id: str, payload: dict[str, bytes]) -> Path:
    target = output_root / version_id
    target.mkdir(parents=True, exist_ok=True)
    for name in sorted(name for name in payload if name != "manifest.json") + ["manifest.json"]:
        destination = target / name
        expected = payload[name]
        if destination.exists():
            if destination.read_bytes() != expected:
                raise ValueError(f"Immutable P2 fragment output conflicts: {destination}")
            continue
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        try:
            temporary.write_bytes(expected)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def load_student_tokenizer(tokenizer_id: str, revision: str) -> tuple[Any, dict[str, Any]]:
    try:
        import transformers
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Transformers is required: install the repository's [app] or [embeddings] extra") from exc
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, revision=revision, use_fast=True)
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("A fast tokenizer is required for reproducible tokenizer identity")
    config = {
        "model_id": tokenizer_id,
        "requested_revision": revision,
        "resolved_revision": tokenizer.init_kwargs.get("_commit_hash"),
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_sha256": sha256(tokenizer.backend_tokenizer.to_str().encode("utf-8")),
        "transformers_version": transformers.__version__,
        "model_max_length": tokenizer.model_max_length,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    return tokenizer, config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, help="Explicit Task 03 split version folder")
    parser.add_argument("--splits-root", type=Path, default=DEFAULT_SPLITS_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tokenizer-id", default="openai/clip-vit-base-patch32",
                        help="STUDENT model tokenizer; change only if training model changes")
    parser.add_argument("--tokenizer-revision", default="main")
    parser.add_argument("--max-tokens", type=int, default=77,
                        help="Maximum TOTAL tokens including BOS/EOS")
    parser.add_argument("--target-tokens", type=int, default=55)
    parser.add_argument("--min-tokens", type=int, default=10,
                        help="Shorter fragments are retained but ineligible for mining")
    args = parser.parse_args(argv)
    try:
        source = resolve_split(args.split_dir, args.splits_root)
        source_manifest, texts, manifest_sha = read_verified_split(source)
        tokenizer, tokenizer_spec = load_student_tokenizer(args.tokenizer_id, args.tokenizer_revision)
        actual_model_max = tokenizer.model_max_length
        if (type(actual_model_max) is int and actual_model_max < 1_000_000
            and args.max_tokens > actual_model_max):
            raise ValueError(f"--max-tokens={args.max_tokens} exceeds tokenizer limit {actual_model_max}")
        from functools import lru_cache

        @lru_cache(maxsize=50000)
        def count(fragment: str) -> int:
            return len(tokenizer.encode(fragment, add_special_tokens=True, truncation=False))

        version_id, payload, summary = create_fragment_files(
            source_manifest, manifest_sha, texts, count,
            tokenizer_metadata=tokenizer_spec, max_tokens=args.max_tokens,
            target_tokens=args.target_tokens, min_tokens=args.min_tokens,
        )
        output = write_local(args.output_root, version_id, payload)
    except Exception as exc:
        print(f"[ERROR] P2 Task 04: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print("\n=== P2 TASK 04: VERBATIM TEXT FRAGMENTS ===")
    print(f"Source split:  {summary['source_split_id']}")
    print(f"Version:       {version_id}")
    print(f"Tokenizer:     {tokenizer_spec['model_id']} ({tokenizer_spec['requested_revision']})")
    print(f"Max tokens:    {args.max_tokens} (with special tokens)")
    for name in SPLITS:
        stat = summary["splits"][name]
        print(f"{name:12} {stat['source_descriptions']:5} descriptions -> "
              f"{stat['fragments']:5} fragments ({stat['eligible_for_pair_mining']} mining-eligible)")
    print(f"Cross-split normalized duplicates: {summary['cross_split_duplicate_normalized_texts']}")
    print(f"Output:        {output}")
    print("No image-text pairs and no embeddings were generated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
