"""Task 12 tests avoid MinIO, CLIP downloads and Windows symlink privileges."""
import json
from pathlib import Path

import pytest
from src.p2.evaluation import independent_benchmark as b
from src.p2.evaluation import finalize_data_management as f
from src.p2.publication import publish_artifacts as pub


def make_version(directory, key, files, extra=None):
    directory.mkdir(parents=True, exist_ok=True)
    files = b.make_files(files, key=key, version=directory.name, extra=extra or {})
    b.store_immutable(directory, files)
    return directory


def scenario(tmp_path, n=33):
    split = tmp_path / 'data/p2/dataset_preparation/splits/split-v1-1234567890abcdef'
    imgs = []
    for i in range(1, n + 1):
        key = f'images/img{i}.jpg'
        imgs.append({'image_id': key, 'trusted_bucket': '3.trusted-zone',
                     'trusted_object_key': key, 'trusted_object_sha256': f'{i:064x}',
                     'game_id': i, 'group_id': f'game:{i}', 'eligible_for_grouped_split': True})
    make_version(split, 'split_id', {
        'test_images.jsonl': b.jsonl_bytes(imgs),
        'summary.json': b.json_bytes({'schema_version': 1, 'source_corpus_id': 'corpus',
                                      'splits': {'test': {'images': n}}})},
        extra={'source_corpus_id': 'corpus'})
    sample, _ = b.prepare(split, tmp_path / 'data/p2/evaluation/samples', count=n, seed=42)
    ann_root = tmp_path / 'data/p2/evaluation/annotations'
    samples, _, _ = b.read_sample(sample)
    for i, row in enumerate(samples):
        b.save_annotation(sample, 'david', row['sample_id'], status='captioned',
                          caption=f'A fantasy warrior with a dark cloak stands near castle number {i}.',
                          visual_type='gameplay' if i < 10 else 'unknown', root=ann_root)
    bench, _ = b.export_benchmark(sample, 'david',
                                   tmp_path / 'data/p2/evaluation/benchmarks',
                                   annotations_root=ann_root, min_captioned=32)
    pair = tmp_path / 'data/p2/dataset_preparation/paired_datasets/pairs-v1-1234567890abcdef'
    pair_report = {
        'schema_version': 1, 'source': {'split_id': split.name}, 'selection_rule': 'mutual_rank1',
        'splits': {'train': {'selected': 921, 'total_images': 2576, 'coverage_fraction': 0.3575},
                   'validation': {'selected': 251}, 'test': {'selected': 231}},
        'audit_pilot': {'train': {'valid': 8, 'sampled_matches': 9},
                        'validation_held_out': {'valid': 7, 'sampled_matches': 7},
                        'test_is_independent_ground_truth': False},
        'qualitative_review_observations': {'generic_fragments': 'broad visual claims'},
    }
    make_version(pair, 'paired_dataset_id', {'summary.json': b.json_bytes(pair_report)})
    aug = tmp_path / 'data/p2/augmentation/augmentation-v1-1234567890abcdef'
    make_version(aug, 'augmentation_id', {'summary.json': b.json_bytes({
        'schema_version': 1, 'source_pairs_id': pair.name, 'train_weak_pairs': 921,
        'images_copied': 0, 'model_training_performed': False})})
    handoff_root = tmp_path / 'data/p2/training_inputs'
    for i, size in enumerate([4, 16]):
        h = handoff_root / f'handoff-v1-{i:016x}'
        make_version(h, 'handoff_id', {'summary.json': b.json_bytes({
            'schema_version': 1, 'source_pairs_id': pair.name,
            'source_augmentation_id': aug.name, 'batch_size': size,
            'batches_per_epoch': 231 if size == 4 else 58,
            'duplicate_normalized_texts_within_batch': 0})})
    return {'benchmark_dir': bench, 'sample_dir': sample, 'split_dir': split,
            'pair_dir': pair, 'augmentation_dir': aug, 'handoff_root': handoff_root,
            'annotations_root': ann_root}


def test_verification_and_report(tmp_path):
    setup = scenario(tmp_path)
    report, captions = f.verify_benchmark(setup['benchmark_dir'], setup['sample_dir'],
                                          setup['split_dir'], annotations_root=setup['annotations_root'])
    assert report['human_captioned'] == 33
    assert report['teacher_independent'] is True
    assert len(captions) == 33
    version, files, summary = f.compile_report(**setup)
    assert version.startswith('dmreport-v1-')
    assert summary['evaluation']['visual_types']['unknown'] == 23
    assert [h['batch_size'] for h in summary['training']['handoffs']] == [4, 16]
    assert 'test benchmark' in files['report.md'].decode().lower()
    target = tmp_path / 'data/p2/reports' / version
    b.store_immutable(target, files)
    b.store_immutable(target, files)  # idempotent
    assert len(pub.read_version(target, 'data-management-report')) == 3


def test_publication_collects_benchmark_sample_and_report_only(tmp_path):
    setup = scenario(tmp_path)
    version, files, _ = f.compile_report(**setup)
    b.store_immutable(tmp_path / 'data/p2/reports' / version, files)
    rows = pub.collect(tmp_path, categories={'evaluation-samples', 'evaluation-benchmark',
                                             'data-management-report'})
    keys = [r['key'] for r in rows]
    assert len(keys) == 3 + 5 + 3  # sample, benchmark, report including manifests
    assert all('/annotations/' not in key for key in keys)
    assert any('eval_captions.jsonl' in key for key in keys)
    assert any(key.endswith('/report.md') for key in keys)
    assert all(row['size_bytes'] >= 0 for row in rows)


def test_reviewer_annotation_changed(tmp_path):
    setup = scenario(tmp_path)
    annot = next(setup['annotations_root'].rglob('*.jsonl'))
    annot.write_text(annot.read_text() + '\n')
    with pytest.raises(ValueError, match='annotations hash'):
        f.verify_benchmark(setup['benchmark_dir'], setup['sample_dir'],
                           setup['split_dir'], annotations_root=setup['annotations_root'])


def test_missing_original_annotations(tmp_path):
    setup = scenario(tmp_path)
    next(setup['annotations_root'].rglob('*.jsonl')).unlink()
    with pytest.raises(ValueError, match='Missing original human annotation'):
        f.verify_benchmark(setup['benchmark_dir'], setup['sample_dir'],
                           setup['split_dir'], annotations_root=setup['annotations_root'])


def test_tampered_benchmark_file(tmp_path):
    setup = scenario(tmp_path)
    cap = setup['benchmark_dir'] / 'eval_captions.jsonl'
    cap.write_text('modification')
    with pytest.raises(ValueError, match='changed'):
        f.verify_benchmark(setup['benchmark_dir'], setup['sample_dir'],
                           setup['split_dir'], annotations_root=setup['annotations_root'])


def test_self_consistent_benchmark_with_forged_test_provenance(tmp_path):
    setup = scenario(tmp_path)
    benchdir = setup['benchmark_dir']
    captions = b.load_jsonl((benchdir / 'eval_captions.jsonl').read_bytes(), filename='eval_captions.jsonl')
    images = b.load_jsonl((benchdir / 'eval_images.jsonl').read_bytes(), filename='eval_images.jsonl')
    images[0]['trusted_object_sha256'] = '0' * 64
    original_manifest = json.loads((benchdir / 'manifest.json').read_text())
    original_manifest['files']['eval_images.jsonl']['sha256'] = b.digest(b.jsonl_bytes(images))
    (benchdir / 'eval_images.jsonl').write_bytes(b.jsonl_bytes(images))
    (benchdir / 'manifest.json').write_bytes(b.json_bytes(original_manifest))
    # The benchmark SHA changed, but the file is internally consistent.
    with pytest.raises(ValueError, match='differs'):
        f.verify_benchmark(benchdir, setup['sample_dir'],
                           setup['split_dir'], annotations_root=setup['annotations_root'])


def test_train_and_test_split_lineage_mismatch(tmp_path):
    setup = scenario(tmp_path)
    pair_file = setup['pair_dir'] / 'summary.json'
    content = json.loads(pair_file.read_text())
    content['source']['split_id'] = 'split-v1-ffffffffffffffff'
    manifest_file = setup['pair_dir'] / 'manifest.json'
    mf = json.loads(manifest_file.read_text())
    mf['files']['summary.json'] = {'sha256': b.digest(b.json_bytes(content)),
                                  'bytes': len(b.json_bytes(content))}
    pair_file.write_bytes(b.json_bytes(content))
    manifest_file.write_bytes(b.json_bytes(mf))
    with pytest.raises(ValueError, match='do not share'):
        f.compile_report(**setup)


def test_handoff_duplicate_text_must_be_zero(tmp_path):
    setup = scenario(tmp_path)
    h = sorted(setup['handoff_root'].glob('handoff-v1-*'))[0]
    summary_path = h / 'summary.json'
    content = json.loads(summary_path.read_text())
    content['duplicate_normalized_texts_within_batch'] = 1
    body = b.json_bytes(content)
    mf = json.loads((h / 'manifest.json').read_text())
    mf['files']['summary.json'] = {'sha256': b.digest(body), 'bytes': len(body)}
    summary_path.write_bytes(body)
    (h / 'manifest.json').write_bytes(b.json_bytes(mf))
    with pytest.raises(ValueError, match='duplicate text'):
        f.compile_report(**setup)


def test_bad_reviewer_cannot_be_used_as_path(tmp_path):
    setup = scenario(tmp_path)
    summary_path = setup['benchmark_dir'] / 'summary.json'
    content = json.loads(summary_path.read_text())
    content['reviewer'] = '../../unsafe'
    body = b.json_bytes(content)
    mf = json.loads((setup['benchmark_dir'] / 'manifest.json').read_text())
    mf['files']['summary.json'] = {'sha256': b.digest(body), 'bytes': len(body)}
    summary_path.write_bytes(body)
    (setup['benchmark_dir'] / 'manifest.json').write_bytes(b.json_bytes(mf))
    with pytest.raises(ValueError, match='Reviewer'):
        f.verify_benchmark(setup['benchmark_dir'], setup['sample_dir'],
                           setup['split_dir'], annotations_root=setup['annotations_root'])


def test_report_rechecks_source_hash_before_publication(tmp_path):
    setup = scenario(tmp_path)
    version, files, _ = f.compile_report(**setup)
    target = tmp_path / 'data/p2/reports' / version
    b.store_immutable(target, files)
    (target / 'report.md').write_text('tampered after creation')
    with pytest.raises(ValueError, match='mismatch'):
        pub.collect(tmp_path, categories={'data-management-report'})


def test_one_rejects_multiple_versions(tmp_path):
    parent = tmp_path / 'x'
    for name in ('eval-v1-0000000000000001', 'eval-v1-0000000000000002'):
        (parent/name).mkdir(parents=True)
    with pytest.raises(ValueError, match='exactly one'):
        f.one(parent, r'eval-v1-[0-9a-f]{16}', None, 'benchmark')
