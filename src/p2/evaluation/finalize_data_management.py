"""Task 12: validate teacher-independent P2 benchmark and seal a lineage report.

Usage from the repository root:

    python -m src.p2.evaluation.finalize_data_management --check-only
    python -m src.p2.evaluation.finalize_data_management --write

The command checks the Task 03 test split, Task 07 weak training pairs,
Task 08 augmentation, Task 09 handoff versions, Task 11 sample/annotations,
and exported Task 11 benchmark. No MinIO access or model inference.

Only --write creates a new immutable local report under data/p2/reports.
Use Task 10 publication --category to publish the final benchmark and report.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

from src.p2.evaluation import independent_benchmark as benchmark
from src.p2.publication import publish_artifacts as publisher

ROOT = Path(__file__).resolve().parents[3]
PAIR_ROOT = ROOT / "data/p2/dataset_preparation/paired_datasets"
AUGMENTATION_ROOT = ROOT / "data/p2/augmentation"
HANDOFF_ROOT = ROOT / "data/p2/training_inputs"
REPORT_ROOT = ROOT / "data/p2/reports"


def one(root: Path, pattern: str, explicit: Path | None, label: str) -> Path:
    if explicit is not None:
        target = explicit.resolve()
        if not re.fullmatch(pattern, target.name):
            raise ValueError(f"Invalid {label} version name: {target}")
        if not (target / 'manifest.json').is_file():
            raise FileNotFoundError(f"Missing {label} manifest: {target}")
        return target
    paths = sorted(p for p in root.iterdir() if p.is_dir() and re.fullmatch(pattern, p.name)) if root.is_dir() else []
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one {label} version under {root} (found {len(paths)}); pass an explicit --*-dir")
    return paths[0]


def load_summary(folder: Path, category: str) -> tuple[dict[str, Any], str]:
    rows = publisher.read_version(folder, category)
    files = {Path(row['path']).name: row for row in rows}
    if 'summary.json' not in files:
        raise ValueError(f'Missing summary in {folder}')
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    if not isinstance(summary, dict) or summary.get('schema_version') != 1:
        raise ValueError(f'Invalid versioned summary: {folder}')
    return summary, publisher.sha256_file(folder / 'manifest.json')


def verify_benchmark(benchmark_dir: Path, sample_dir: Path, split_dir: Path,
                     *, annotations_root: Path | None = None) -> tuple[dict, list[dict]]:
    """Strictly compare every exported human label with the original test sample.

    A valid manifest alone is insufficient: this verifies that labels, reference
    pairs and image SHA256s are consistent with the separate Test split and
    annotator source file, without consulting the teacher or training texts.
    """
    bm, content, benchmark_sha = benchmark.checked_version(
        benchmark_dir, key='benchmark_id', prefix='eval',
        required={'summary.json', 'eval_images.jsonl', 'eval_captions.jsonl', 'pairs.jsonl'})
    summary = json.loads(content['summary.json'])
    sample_rows, sample_summary, sample_sha = benchmark.read_sample(sample_dir)
    split, split_files, split_sha = benchmark.checked_version(
        split_dir, key='split_id', prefix='split', required={'test_images.jsonl', 'summary.json'})

    if (bm.get('source_sample_id') != sample_dir.name or
        bm.get('source_sample_manifest_sha256') != sample_sha or
        summary.get('source_sample_id') != sample_dir.name or
        summary.get('source_sample_manifest_sha256') != sample_sha or
        summary.get('source_split_id') != split_dir.name or
        summary.get('source_split_manifest_sha256') != split_sha or
        sample_summary.get('source_split_id') != split_dir.name or
        sample_summary.get('source_split_manifest_sha256') != split_sha):
        raise ValueError('Benchmark/sample/test-split lineage mismatch')
    if (summary.get('test_images_only') is not True or
        summary.get('human_authored_captions_from_pixels') is not True or
        summary.get('teacher_candidate_pairs_used') is not False or
        summary.get('training_images_or_pseudo_label_texts_used') is not False):
        raise ValueError('Benchmark is not marked independent of teacher/training')
    reviewer = summary.get('reviewer')
    if not isinstance(reviewer, str):
        raise ValueError('Missing human reviewer')
    reviewer = benchmark.reviewer_name(reviewer)
    a_path = benchmark.annotations_path(sample_dir, reviewer,
        root=annotations_root if annotations_root is not None else benchmark.ANNOTATIONS_ROOT)
    if not a_path.is_file() or a_path.is_symlink():
        raise ValueError('Missing original human annotation file; do not claim verified human provenance')
    if bm.get('human_annotations_sha256') != benchmark.digest(a_path.read_bytes()):
        raise ValueError('Original human annotations hash differs from export')
    labels = benchmark.read_annotations(sample_dir, reviewer, sample_sha, sample_rows,
        root=annotations_root if annotations_root is not None else benchmark.ANNOTATIONS_ROOT)
    if len(labels) != len(sample_rows):
        raise ValueError('Human annotations are not complete')

    eval_images = benchmark.load_jsonl(content['eval_images.jsonl'], filename='eval_images.jsonl')
    eval_captions = benchmark.load_jsonl(content['eval_captions.jsonl'], filename='eval_captions.jsonl')
    pairs = benchmark.load_jsonl(content['pairs.jsonl'], filename='pairs.jsonl')
    test_rows = benchmark.load_jsonl(split_files['test_images.jsonl'], filename='test_images.jsonl')
    test_by_id = {r['image_id']: r for r in test_rows}
    if len(test_by_id) != len(test_rows):
        raise ValueError('Repeated original test image IDs')
    sample_by_id = {r['image_id']: r for r in sample_rows}
    if len(sample_by_id) != len(sample_rows):
        raise ValueError('Repeated sample image IDs')
    if (not eval_images or len(eval_images) != len(eval_captions) or len(eval_images) != len(pairs)
        or len(eval_images) != summary.get('human_captioned')
        or len(sample_rows) != summary.get('images_sampled')
        or summary.get('excluded_unusable') != len(sample_rows) - len(eval_images)):
        raise ValueError('Benchmark counts are inconsistent')
    if len(eval_images) < 32:
        raise ValueError('Benchmark must have at least 32 human-captioned examples')
    if any(r['source_split'] != 'test' for r in sample_rows):
        raise ValueError('Sample includes non-test image')

    image_ids = [r['image_id'] for r in eval_images]
    caption_ids = [r['caption_id'] for r in eval_captions]
    if len(set(image_ids)) != len(image_ids) or len(set(caption_ids)) != len(caption_ids):
        raise ValueError('Duplicate evaluation image or caption')
    if len({r.get('group_id') for r in eval_images}) != len(eval_images):
        raise ValueError('Multiple images from same game in benchmark')
    expected_image_keys = {'sample_id', 'image_id', 'trusted_bucket',
                           'trusted_object_key', 'trusted_object_sha256', 'group_id'}
    normalized_texts: list[str] = []
    expected_visual_types = Counter()
    for i, (img, cap, pair) in enumerate(zip(eval_images, eval_captions, pairs)):
        img_id = img['image_id']
        if img_id not in sample_by_id or img_id not in test_by_id:
            raise ValueError(f'Evaluation image not in original test sample: {img_id}')
        sample = sample_by_id[img_id]
        original = test_by_id[img_id]
        if any(img.get(key) != sample.get(key) for key in expected_image_keys):
            raise ValueError(f'Benchmark image differs from sampled source: {img_id}')
        if any(img.get(key) != original.get(key) for key in
               ('image_id', 'trusted_bucket', 'trusted_object_key', 'trusted_object_sha256', 'group_id')):
            raise ValueError(f'Evaluation image differs from original test split: {img_id}')
        if (pair != {'image_id': img_id, 'caption_id': cap['caption_id']}
            or cap['image_id'] != img_id
            or cap['caption_id'] != f"caption-{sample['sample_id']}"):
            raise ValueError(f'Broken image/caption pairing at position {i}')
        label = labels.get(sample['sample_id'])
        if not label or label['status'] != 'captioned':
            raise ValueError(f'No captioned human annotation for {img_id}')
        if cap.get('text') != label['caption'] or cap.get('visual_type') != label['visual_type']:
            raise ValueError(f'Exported caption differs from saved annotation: {img_id}')
        if cap.get('visual_type') not in benchmark.VALID_TYPES:
            raise ValueError('Unknown visual type label')
        norm = benchmark.normalize_caption(cap['text'])
        if not norm:
            raise ValueError('Empty caption text')
        normalized_texts.append(norm)
        expected_visual_types[cap['visual_type']] += 1
    if len(normalized_texts) != len(set(normalized_texts)):
        raise ValueError('Duplicate captions invalidate one-to-one retrieval')
    if dict(expected_visual_types) != summary.get('visual_types'):
        raise ValueError('Visual-type counts do not match exported captions')
    if set(image_ids) != {row['image_id'] for row in sample_rows
                         if labels[row['sample_id']]['status'] == 'captioned'}:
        raise ValueError('Benchmark omits or adds captioned test images')
    if {r['sample_id'] for r in sample_rows if labels[r['sample_id']]['status'] == 'unusable'} != set(summary.get('excluded_sample_ids', [])):
        raise ValueError('Unusable image exclusions differ from annotations')
    return {
        'benchmark_id': benchmark_dir.name,
        'benchmark_manifest_sha256': benchmark_sha,
        'sample_id': sample_dir.name,
        'sample_manifest_sha256': sample_sha,
        'split_id': split_dir.name,
        'split_manifest_sha256': split_sha,
        'reviewer': reviewer,
        'sampled_test_images': len(sample_rows),
        'human_captioned': len(eval_images),
        'excluded_unusable': len(sample_rows) - len(eval_images),
        'distinct_games': len({r['group_id'] for r in eval_images}),
        'visual_types': dict(expected_visual_types),
        'teacher_independent': True,
        'protocol': 'fixed-gallery, one-to-one, bidirectional image-text retrieval',
    }, eval_captions


def compile_report(*, benchmark_dir: Path, sample_dir: Path, split_dir: Path,
                   pair_dir: Path, augmentation_dir: Path, handoff_root: Path,
                   annotations_root: Path | None = None) -> tuple[str, dict[str, bytes], dict]:
    report, _ = verify_benchmark(benchmark_dir, sample_dir, split_dir,
                                 annotations_root=annotations_root)
    pair_summary, pair_sha = load_summary(pair_dir, 'pairs')
    aug_summary, aug_sha = load_summary(augmentation_dir, 'augmentation')
    if pair_summary.get('source', {}).get('split_id') != report['split_id']:
        raise ValueError('Training pairs and benchmark do not share Task 03 split')
    if aug_summary.get('source_pairs_id') != pair_dir.name:
        raise ValueError('Augmentation references another training dataset')
    handoffs = []
    for folder in sorted(handoff_root.glob('handoff-v1-*')) if handoff_root.is_dir() else []:
        if not folder.is_dir():
            raise ValueError('Invalid handoff version')
        hs, hsha = load_summary(folder, 'handoff')
        if (hs.get('source_pairs_id') != pair_dir.name or
            hs.get('source_augmentation_id') != augmentation_dir.name):
            raise ValueError('Handoff version references a different dataset')
        if hs.get('duplicate_normalized_texts_within_batch') != 0:
            raise ValueError('Handoff may contain duplicate text within a batch')
        handoffs.append({'id': folder.name, 'manifest_sha256': hsha,
                         'batch_size': hs['batch_size'], 'batches_per_epoch': hs['batches_per_epoch']})
    if not handoffs:
        raise ValueError('No verified Task 09 handoff versions found')
    training = {
        'pairs_id': pair_dir.name,
        'pairs_manifest_sha256': pair_sha,
        'selection_rule': pair_summary['selection_rule'],
        'train_weak_pairs': pair_summary['splits']['train']['selected'],
        'train_total_images': pair_summary['splits']['train']['total_images'],
        'train_coverage_fraction': pair_summary['splits']['train']['coverage_fraction'],
        'validation_teacher_proposals_not_ground_truth': pair_summary['splits']['validation']['selected'],
        'test_teacher_diagnostics_not_ground_truth': pair_summary['splits']['test']['selected'],
        'pilot_audit': pair_summary['audit_pilot'],
        'qualitative_observations': pair_summary.get('qualitative_review_observations', {}),
        'augmentation_id': augmentation_dir.name,
        'augmentation_manifest_sha256': aug_sha,
        'augmentation_summary': aug_summary,
        'handoffs': handoffs,
        'training_performed_by_data_management': False,
    }
    if report['human_captioned'] > 0 and report['human_captioned'] != report['distinct_games']:
        raise ValueError('Benchmark is not one image per game')
    summary = {
        'schema_version': 1,
        'status': 'data_preparation_and_teacher_independent_test_benchmark_verified',
        'training': training,
        'evaluation': report,
        'limitations': [
            'Training pairs are teacher-selected weak pseudo-positives, not exhaustive human truth.',
            'Validation teacher proposals and test teacher diagnostics are not independent ground truth.',
            'The human benchmark is a TEST-only fixed gallery, not for model selection or hyperparameter tuning.',
            'One human caption per image does not enumerate all semantically correct matches.',
            '48 images are a small sample; subgroup metrics for menu/cinematic/cover are underpowered.',
            'Visual-type unknown was left as observed by the annotator, not imputed.',
            'Human quality review included domain knowledge and is not a measured population quality guarantee.',
            'Evaluation captions must be checked with the selected student tokenizer before embedding.',
            'Near-duplicate images from distinct games have not been comprehensively audited.',
            'No CLIP baseline, fine-tuning, accuracy improvements, or end-to-end inference measurements are claimed.',
        ],
    }
    types = report['visual_types']
    document = f"""# P2 Data Management — reproducible handoff report

## Scope and outputs

- Training dataset: `{training['pairs_id']}` — **{training['train_weak_pairs']}** weak Jina-selected image–text pairs.
- Training selection: **{training['selection_rule']}**; train coverage **{training['train_coverage_fraction']:.1%}** of {training['train_total_images']} images.
- Augmentation: `{training['augmentation_id']}` — train-only online mild crop and color jitter; source images remain immutable.
- CLIP DataLoader configurations: {', '.join(f"batch {h['batch_size']} ({h['batches_per_epoch']} batches/epoch)" for h in handoffs)}; no identical normalized texts inside a batch.
- Held-out test benchmark: `{report['benchmark_id']}` — **{report['human_captioned']}** human-written captions over **{report['distinct_games']}** distinct test games; {report['excluded_unusable']} excluded.
- Manual visual types: {', '.join(f'{k}={v}' for k,v in sorted(types.items()))}.

## Methodological justification

1. Source images and descriptions originate in P1 Trusted. Task 03 grouped split keeps a game in a single split before semantic pairing.
2. Sentence fragments originate from source descriptions; Jina CLIP v2 mines candidate similarities. Positive labels are not constructed using game IDs.
3. Task 06 human review informed the conservative mutual-rank selection. The resulting 921 training positives are **weak pseudo-labels** and can be wrong.
4. Task 08 performs visual augmentation only in train; Task 09 prepares batches without repeating normalized texts within one batch.
5. Task 11 drew new images directly from the test split and one annotator wrote captions by visual inspection, **without Jina candidate texts or RAWG training fragments**. Exact image SHA256s and human-annotation provenance have been verified against the exported benchmark.

## Evaluation protocol

Compare original `openai/clip-vit-base-patch32` against the fine-tuned student on the **same fixed gallery of {report['human_captioned']} images and {report['human_captioned']} captions**, using both image→text and text→image retrieval (Recall@1/5/10, MRR). The exact result depends on gallery size. This test benchmark must **not** be used to select checkpoints, hyperparameters or training variants. An independent validation set or a separate development protocol is needed for those choices.

## Caveats

""" + ''.join(f'- {limitation}\n' for limitation in summary['limitations']) + "\n## Provenance\n\n" + f"- Test split: `{report['split_id']}` (`{report['split_manifest_sha256']}`).\n" + f"- Task 11 sample: `{report['sample_id']}` (`{report['sample_manifest_sha256']}`).\n" + f"- Task 11 benchmark: `{report['benchmark_id']}` (`{report['benchmark_manifest_sha256']}`).\n" + f"- Task 07 train pairs: `{training['pairs_id']}` (`{pair_sha}`).\n" + f"- Task 08 augmentation: `{training['augmentation_id']}` (`{aug_sha}`).\n"

    files = {
        'summary.json': benchmark.json_bytes(summary),
        'report.md': document.encode('utf-8'),
    }
    identity = {'source_sha256s': [report['benchmark_manifest_sha256'], report['sample_manifest_sha256'],
                                  report['split_manifest_sha256'], pair_sha, aug_sha],
                'handoffs': handoffs,
                'output_hashes': {k: benchmark.digest(v) for k, v in files.items()}}
    version = f"dmreport-v1-{benchmark.digest(benchmark.json_bytes(identity))[:16]}"
    files = benchmark.make_files(files, key='data_management_report_id', version=version,
                                 extra={'source_benchmark_id': report['benchmark_id'],
                                        'source_benchmark_manifest_sha256': report['benchmark_manifest_sha256']})
    return version, files, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-only', action='store_true', help='Validate sources without writing files')
    mode.add_argument('--write', action='store_true', help='Seal an immutable report for Task 10 publication')
    parser.add_argument('--benchmark-dir', type=Path)
    parser.add_argument('--sample-dir', type=Path)
    parser.add_argument('--split-dir', type=Path)
    parser.add_argument('--pairs-dir', type=Path)
    parser.add_argument('--augmentation-dir', type=Path)
    parser.add_argument('--handoff-root', type=Path, default=HANDOFF_ROOT)
    parser.add_argument('--annotations-root', type=Path)
    parser.add_argument('--output-root', type=Path, default=REPORT_ROOT)
    args = parser.parse_args(argv)
    bench_dir = one(benchmark.BENCHMARKS_ROOT, r'eval-v1-[0-9a-f]{16}', args.benchmark_dir, 'benchmark')
    sample_dir = one(benchmark.SAMPLES_ROOT, r'evalsample-v1-[0-9a-f]{16}', args.sample_dir, 'sample')
    split_dir = one(benchmark.SPLITS_ROOT, r'split-v1-[0-9a-f]{16}', args.split_dir, 'split')
    pair_dir = one(PAIR_ROOT, r'pairs-v1-[0-9a-f]{16}', args.pairs_dir, 'pairs')
    aug_dir = one(AUGMENTATION_ROOT, r'augmentation-v1-[0-9a-f]{16}', args.augmentation_dir, 'augmentation')
    version, files, summary = compile_report(
        benchmark_dir=bench_dir, sample_dir=sample_dir, split_dir=split_dir,
        pair_dir=pair_dir, augmentation_dir=aug_dir, handoff_root=args.handoff_root,
        annotations_root=args.annotations_root)
    print(json.dumps({
        'data_management_report_id': version,
        'benchmark_id': summary['evaluation']['benchmark_id'],
        'human_captioned': summary['evaluation']['human_captioned'],
        'train_weak_pairs': summary['training']['train_weak_pairs'],
        'handoff_batch_sizes': [h['batch_size'] for h in summary['training']['handoffs']],
        'publication_ready': True,
        'model_training_performed': False,
    }, ensure_ascii=False, indent=2))
    if args.write:
        benchmark.store_immutable(args.output_root / version, files)
        print(f'Immutable report saved: {args.output_root / version}')
    else:
        print('CHECK ONLY: no new files were written')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
