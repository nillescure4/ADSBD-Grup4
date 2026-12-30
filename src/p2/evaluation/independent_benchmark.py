"""Task 11: teacher-independent, human-written image/caption test benchmark.

Usage from repository root:
  python -m src.p2.evaluation.independent_benchmark prepare --count 48
  python -m streamlit run src/p2/evaluation/caption_app.py --server.port 8503
  python -m src.p2.evaluation.independent_benchmark status
  python -m src.p2.evaluation.independent_benchmark export --reviewer reviewer1

Images are sampled exclusively from the verified Task 03 *test* split.
No Task 05 Jina candidate, RAWG description, or game name is displayed or
used to generate labels. The group_id is used only to sample distinct games.
Original MinIO images are read-only; outputs are local and versioned.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile
from typing import Any
import unicodedata

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SPLITS_ROOT = PROJECT_ROOT / 'data/p2/dataset_preparation/splits'
SAMPLES_ROOT = PROJECT_ROOT / 'data/p2/evaluation/samples'
ANNOTATIONS_ROOT = PROJECT_ROOT / 'data/p2/evaluation/annotations'
BENCHMARKS_ROOT = PROJECT_ROOT / 'data/p2/evaluation/benchmarks'
SHA_RE = re.compile(r'[0-9a-f]{64}\Z')
REVIEWER_RE = re.compile(r'[a-zA-Z0-9_-]{1,48}\Z')
VALID_TYPES = ('gameplay', 'menu', 'cinematic', 'cover', 'other', 'unknown')
STATUSES = ('captioned', 'unusable')


def json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')


def jsonl_bytes(rows: list[dict]) -> bytes:
    return b''.join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8') + b'\n' for r in rows)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checked_version(path: Path, *, key: str, prefix: str, required: set[str]
                    ) -> tuple[dict, dict[str, bytes], str]:
    """Strictly verify local immutable artifacts, including every manifest entry."""
    if not re.fullmatch(re.escape(prefix) + r'-v1-[0-9a-f]{16}', path.name):
        raise ValueError(f'Invalid version directory name: {path.name}')
    mf_path = path / 'manifest.json'
    if mf_path.is_symlink() or not mf_path.is_file():
        raise FileNotFoundError(f'Missing regular manifest: {mf_path}')
    body = mf_path.read_bytes()
    manifest = json.loads(body)
    files = manifest.get('files')
    if manifest.get('schema_version') != 1 or manifest.get(key) != path.name or not isinstance(files, dict):
        raise ValueError(f'Unexpected {prefix} manifest in {path}')
    if not required.issubset(files):
        raise ValueError(f'Missing required files in {path}')
    contents = {}
    for name, spec in files.items():
        if (not isinstance(name, str) or name in ('', '.', '..', 'manifest.json')
            or Path(name).name != name or not isinstance(spec, dict)):
            raise ValueError(f'Unsafe manifest entry: {name}')
        f = path / name
        if f.is_symlink() or not f.is_file():
            raise ValueError(f'Missing regular file: {f}')
        raw = f.read_bytes()
        if len(raw) != spec.get('bytes') or digest(raw) != spec.get('sha256'):
            raise ValueError(f'File changed since publication: {f}')
        contents[name] = raw
    return manifest, contents, digest(body)


def load_jsonl(data: bytes, *, filename: str) -> list[dict]:
    records = []
    for n, line in enumerate(data.decode('utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f'{filename}:{n}: not a JSON object')
        records.append(obj)
    return records


def resolve_single(root: Path, prefix: str, explicit: Path | None = None) -> Path:
    if explicit is not None:
        if not (explicit / 'manifest.json').is_file():
            raise FileNotFoundError(f'Missing manifest: {explicit}')
        return explicit.resolve()
    dirs = sorted(p for p in root.glob(f'{prefix}-v1-*') if p.is_dir() and (p / 'manifest.json').is_file())
    if len(dirs) != 1:
        raise ValueError(f'Expected exactly one {prefix} version in {root}, found {len(dirs)}. Use explicit --dir.')
    return dirs[0]


def make_files(files: dict[str, bytes], *, key: str, version: str, extra: dict) -> dict[str, bytes]:
    data = dict(files)
    data['manifest.json'] = json_bytes({
        'schema_version': 1, key: version, 'immutable': True,
        'files': {n: {'bytes': len(b), 'sha256': digest(b)} for n, b in sorted(files.items())},
        **extra,
    })
    return data


def store_immutable(folder: Path, files: dict[str, bytes]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    unexpected = [p for p in folder.iterdir() if p.name not in files]
    if unexpected:
        raise ValueError(f'Unexpected existing files in immutable output: {unexpected}')
    for name in sorted(n for n in files if n != 'manifest.json') + ['manifest.json']:
        dest = folder / name
        if dest.exists():
            if dest.read_bytes() != files[name]:
                raise ValueError(f'Refusing to overwrite changed immutable output: {dest}')
            continue
        with tempfile.NamedTemporaryFile(dir=folder, prefix='.tmp-', delete=False) as tmp:
            tmp.write(files[name])
            temp = Path(tmp.name)
        try:
            os.replace(temp, dest)
        finally:
            temp.unlink(missing_ok=True)


def sample_test_images(split_dir: Path, *, count: int, seed: int
                       ) -> tuple[list[dict], dict, str]:
    if not 1 <= count <= 200:
        raise ValueError('Count must be between 1 and 200')
    if type(seed) is not int or seed < 0:
        raise ValueError('Seed must be a nonnegative integer')
    sm, source, split_manifest_sha = checked_version(
        split_dir, key='split_id', prefix='split', required={'test_images.jsonl', 'summary.json'})
    summary = json.loads(source['summary.json'])
    if sm.get('source_corpus_id') != summary.get('source_corpus_id'):
        raise ValueError('Split summary/source manifest mismatch')
    rows = load_jsonl(source['test_images.jsonl'], filename='test_images.jsonl')
    if len(rows) != summary['splits']['test']['images']:
        raise ValueError('Test image count differs from split summary')
    groups: dict[str, list[dict]] = defaultdict(list)
    seen_ids, seen_keys = set(), set()
    for row in rows:
        gid = row.get('game_id')
        group_id = row.get('group_id')
        image_id = row.get('image_id')
        key = row.get('trusted_object_key')
        sha = row.get('trusted_object_sha256')
        bucket = row.get('trusted_bucket')
        if (type(gid) is not int or gid <= 0 or group_id != f'game:{gid}'
            or row.get('eligible_for_grouped_split') is not True
            or not isinstance(image_id, str) or not image_id or image_id != key
            or not isinstance(bucket, str) or not bucket
            or not isinstance(sha, str) or not SHA_RE.fullmatch(sha)
            or image_id in seen_ids or (bucket, key) in seen_keys):
            raise ValueError(f'Invalid or repeated verified test image: {image_id!r}')
        seen_ids.add(image_id)
        seen_keys.add((bucket, key))
        groups[group_id].append(row)
    if count > len(groups):
        raise ValueError(f'Only {len(groups)} distinct test games; requested {count}')
    rng = random.Random(seed)
    chosen_groups = sorted(rng.sample(sorted(groups), count))
    images = [rng.choice(sorted(groups[g], key=lambda x: x['image_id'])) for g in chosen_groups]
    rng.shuffle(images)
    output = []
    for ix, row in enumerate(images):
        output.append({
            'sample_id': f"testimg-{digest((sm['split_id'] + '|' + row['image_id']).encode())[:16]}",
            'order': ix + 1,
            'image_id': row['image_id'],
            'trusted_bucket': row['trusted_bucket'],
            'trusted_object_key': row['trusted_object_key'],
            'trusted_object_sha256': row['trusted_object_sha256'],
            'source_split': 'test',
            'group_id': row['group_id'],  # grouping only; UI never displays it
        })
    if len({r['group_id'] for r in output}) != len(output):
        raise AssertionError('Multiple images from same game in benchmark')
    return output, sm, split_manifest_sha


def prepare(split_dir: Path, out_root: Path, *, count: int = 48, seed: int = 42
           ) -> tuple[Path, dict]:
    rows, split_manifest, split_sha = sample_test_images(split_dir, count=count, seed=seed)
    summary = {
        'schema_version': 1, 'source_split_id': split_manifest['split_id'],
        'source_split_manifest_sha256': split_sha, 'source_split': 'test',
        'sampling_seed': seed, 'sampled_test_images': len(rows),
        'distinct_games': len({r['group_id'] for r in rows}),
        'teacher_candidates_used': False,
        'rawg_descriptions_used_to_generate_labels': False,
        'game_metadata_used_to_select_positive_pairs': False,
        'game_metadata_used_only_for_split_and_one_per_game_sampling': True,
        'labels_ready': False,
        'evaluation_task': 'human-authored visually grounded one-caption-per-image retrieval',
        'warning': 'A manually written caption is needed for each test image; no ground truth exists yet.',
    }
    files = {'sample.jsonl': jsonl_bytes(rows), 'summary.json': json_bytes(summary)}
    identity = {'source': split_sha, 'seed': seed, 'count': count, 'sample_sha256': digest(files['sample.jsonl'])}
    version = f"evalsample-v1-{digest(json_bytes(identity))[:16]}"
    files = make_files(files, key='sample_version', version=version,
                       extra={'source_split_id': split_manifest['split_id'], 'source_split_manifest_sha256': split_sha})
    target = out_root / version
    store_immutable(target, files)
    return target, summary


def read_sample(folder: Path) -> tuple[list[dict], dict, str]:
    mf, content, mf_sha = checked_version(folder, key='sample_version', prefix='evalsample',
                                         required={'sample.jsonl', 'summary.json'})
    rows = load_jsonl(content['sample.jsonl'], filename='sample.jsonl')
    summary = json.loads(content['summary.json'])
    if len(rows) != summary.get('sampled_test_images') or not rows:
        raise ValueError('Sample summary does not match records')
    if (mf.get('source_split_id') != summary.get('source_split_id')
        or mf.get('source_split_manifest_sha256') != summary.get('source_split_manifest_sha256')):
        raise ValueError('Sample split lineage mismatch')
    if len({r['sample_id'] for r in rows}) != len(rows) or len({r['group_id'] for r in rows}) != len(rows):
        raise ValueError('Sample IDs or group IDs are duplicated')
    if any(r['source_split'] != 'test' for r in rows):
        raise ValueError('Non-test image in sample')
    return rows, summary, mf_sha


def reviewer_name(raw: str) -> str:
    if not REVIEWER_RE.fullmatch(raw):
        raise ValueError('Reviewer must be 1-48 alphanumeric, dash or underscore characters')
    return raw


def annotations_path(sample_dir: Path, reviewer: str, *, root: Path = ANNOTATIONS_ROOT) -> Path:
    return root / sample_dir.name / f'{reviewer_name(reviewer)}.jsonl'


def normalize_caption(caption: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', caption).casefold().split())


def validated_annotation(entry: dict, row: dict, sample_sha: str, reviewer: str) -> dict:
    if (entry.get('sample_id') != row['sample_id'] or entry.get('image_id') != row['image_id']
        or entry.get('sample_manifest_sha256') != sample_sha or entry.get('reviewer') != reviewer):
        raise ValueError('Annotation does not match immutable sample or reviewer')
    status = entry.get('status')
    if status not in STATUSES or entry.get('visual_type') not in VALID_TYPES:
        raise ValueError('Invalid annotation status or visual type')
    caption = entry.get('caption')
    notes = entry.get('notes')
    if not isinstance(caption, str) or not isinstance(notes, str) or len(notes) > 1000:
        raise ValueError('Invalid caption or notes')
    if status == 'captioned':
        words = caption.strip().split()
        if len(words) < 6 or len(words) > 35 or len(caption) > 250:
            raise ValueError('Captions need 6-35 words and at most 250 characters')
    else:
        if caption.strip() or len(notes.strip()) < 8:
            raise ValueError('Unusable image requires no caption and a reason of >= 8 characters')
    return entry


def read_annotations(sample_dir: Path, reviewer: str, sample_sha: str,
                     rows: list[dict], *, root: Path = ANNOTATIONS_ROOT) -> dict[str, dict]:
    path = annotations_path(sample_dir, reviewer, root=root)
    if not path.exists():
        return {}
    if path.is_symlink():
        raise ValueError('Symlink annotation file is prohibited')
    source = {r['sample_id']: r for r in rows}
    annotations: dict[str, dict] = {}
    for entry in load_jsonl(path.read_bytes(), filename=str(path)):
        sid = entry.get('sample_id')
        if sid not in source or sid in annotations:
            raise ValueError(f'Unknown or repeated annotation sample_id: {sid}')
        annotations[sid] = validated_annotation(entry, source[sid], sample_sha, reviewer)
    return annotations


def save_annotation(sample_dir: Path, reviewer: str, sample_id: str,
                    *, status: str, caption: str, visual_type: str, notes: str = '',
                    root: Path = ANNOTATIONS_ROOT) -> Path:
    reviewer = reviewer_name(reviewer)
    rows, _, sample_sha = read_sample(sample_dir)
    mapping = {r['sample_id']: r for r in rows}
    if sample_id not in mapping:
        raise ValueError('Unknown sample ID')
    existing = read_annotations(sample_dir, reviewer, sample_sha, rows, root=root)
    record = {
        'sample_id': sample_id, 'image_id': mapping[sample_id]['image_id'],
        'sample_manifest_sha256': sample_sha,
        'reviewer': reviewer,
        'status': status, 'caption': caption.strip(), 'visual_type': visual_type,
        'notes': notes.strip(), 'edited_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }
    validated_annotation(record, mapping[sample_id], sample_sha, reviewer)
    existing[sample_id] = record
    path = annotations_path(sample_dir, reviewer, root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError('Symlink annotation file is prohibited')
    body = jsonl_bytes([existing[r['sample_id']] for r in rows if r['sample_id'] in existing])
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.tmp-', delete=False) as tmp:
        tmp.write(body)
        temp = Path(tmp.name)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def export_benchmark(sample_dir: Path, reviewer: str, out_root: Path,
                     *, annotations_root: Path = ANNOTATIONS_ROOT,
                     min_captioned: int = 32) -> tuple[Path, dict]:
    if min_captioned < 1:
        raise ValueError('min_captioned must be positive')
    reviewer = reviewer_name(reviewer)
    rows, sample_summary, sample_sha = read_sample(sample_dir)
    annotations = read_annotations(sample_dir, reviewer, sample_sha, rows, root=annotations_root)
    if len(annotations) != len(rows):
        raise ValueError(f'Incomplete human review: {len(annotations)}/{len(rows)} images')
    retained = [r for r in rows if annotations[r['sample_id']]['status'] == 'captioned']
    if len(retained) < min_captioned:
        raise ValueError(f'Only {len(retained)} captions; require at least {min_captioned}')
    norm = [normalize_caption(annotations[r['sample_id']]['caption']) for r in retained]
    if len(set(norm)) != len(norm):
        raise ValueError('Repeated caption texts would invalidate one-to-one retrieval benchmark')
    a_path = annotations_path(sample_dir, reviewer, root=annotations_root)
    a_sha = digest(a_path.read_bytes())
    eval_images = [{k: r[k] for k in ('sample_id', 'image_id', 'trusted_bucket',
                    'trusted_object_key', 'trusted_object_sha256', 'group_id')} for r in retained]
    eval_captions = [{
        'caption_id': f"caption-{r['sample_id']}",
        'image_id': r['image_id'],
        'text': annotations[r['sample_id']]['caption'],
        'visual_type': annotations[r['sample_id']]['visual_type'],
    } for r in retained]
    pairs = [{'image_id': r['image_id'], 'caption_id': f"caption-{r['sample_id']}"}
             for r in retained]
    skipped = [r['sample_id'] for r in rows if annotations[r['sample_id']]['status'] == 'unusable']
    summary = {
        'schema_version': 1,
        'source_sample_id': sample_dir.name,
        'source_sample_manifest_sha256': sample_sha,
        'source_split_id': sample_summary['source_split_id'],
        'source_split_manifest_sha256': sample_summary['source_split_manifest_sha256'],
        'reviewer': reviewer, 'images_sampled': len(rows),
        'human_captioned': len(retained), 'excluded_unusable': len(skipped),
        'excluded_sample_ids': skipped,
        'visual_types': dict(Counter(x['visual_type'] for x in eval_captions)),
        'teacher_candidate_pairs_used': False,
        'human_authored_captions_from_pixels': True,
        'test_images_only': True,
        'training_images_or_pseudo_label_texts_used': False,
        'evaluation_protocol': 'bidirectional image-text retrieval using human captions, one-to-one in fixed gallery',
        'caveats': [
            'One human caption is not exhaustive ground truth: semantically overlapping images may be legitimate alternatives.',
            'Small fixed gallery scores depend on gallery size; report size and Recall@K explicitly.',
            'Single annotator; manual visual-type tags are observations, not automatically verified labels.',
            'Captions must be checked with the actual CLIP tokenizer before evaluation (77-token limit).',
            'Human captions are not RAWG fragments; this evaluates visually grounded caption retrieval.',
        ],
    }
    files = {
        'eval_images.jsonl': jsonl_bytes(eval_images),
        'eval_captions.jsonl': jsonl_bytes(eval_captions),
        'pairs.jsonl': jsonl_bytes(pairs),
        'summary.json': json_bytes(summary),
    }
    identity = {'sample_sha256': sample_sha, 'annotations_sha256': a_sha,
                'pairs_sha256': digest(files['pairs.jsonl']),
                'captions_sha256': digest(files['eval_captions.jsonl'])}
    version = f"eval-v1-{digest(json_bytes(identity))[:16]}"
    files = make_files(files, key='benchmark_id', version=version,
                       extra={'source_sample_id': sample_dir.name,
                              'source_sample_manifest_sha256': sample_sha,
                              'human_annotations_sha256': a_sha})
    folder = out_root / version
    store_immutable(folder, files)
    return folder, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='command', required=True)
    pp = cmd.add_parser('prepare', help='Sample test images without looking at teacher predictions')
    pp.add_argument('--split-dir', type=Path, help='Explicit Task 03 split version')
    pp.add_argument('--count', type=int, default=48)
    pp.add_argument('--seed', type=int, default=42)
    pp.add_argument('--output-root', type=Path, default=SAMPLES_ROOT)
    st = cmd.add_parser('status', help='Show progress in human captioning')
    st.add_argument('--sample-dir', type=Path)
    st.add_argument('--reviewer', default='reviewer1')
    exp = cmd.add_parser('export', help='Export independent benchmark only when fully annotated')
    exp.add_argument('--sample-dir', type=Path)
    exp.add_argument('--reviewer', default='reviewer1')
    exp.add_argument('--min-captioned', type=int, default=32)
    exp.add_argument('--output-root', type=Path, default=BENCHMARKS_ROOT)
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        split = resolve_single(SPLITS_ROOT, 'split', args.split_dir)
        path, summary = prepare(split, args.output_root, count=args.count, seed=args.seed)
        print(json.dumps({'sample_dir': str(path), **summary}, indent=2, ensure_ascii=False))
    elif args.command == 'status':
        sample = resolve_single(SAMPLES_ROOT, 'evalsample', args.sample_dir)
        rows, _, sha = read_sample(sample)
        labels = read_annotations(sample, args.reviewer, sha, rows)
        print(json.dumps({'sample_dir': str(sample), 'reviewer': args.reviewer,
                          'total': len(rows), 'reviewed': len(labels),
                          'captioned': sum(v['status'] == 'captioned' for v in labels.values()),
                          'unusable': sum(v['status'] == 'unusable' for v in labels.values()),
                          'pending': len(rows) - len(labels)}, indent=2))
    elif args.command == 'export':
        sample = resolve_single(SAMPLES_ROOT, 'evalsample', args.sample_dir)
        path, summary = export_benchmark(sample, args.reviewer, args.output_root,
                                         min_captioned=args.min_captioned)
        print(json.dumps({'benchmark_dir': str(path), **summary}, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
