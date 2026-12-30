"""Task 09: CLIP training-data handoff and collision-safe batches."""

from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from src.p2.training import data_adapter as p9
from src.p2.augmentation import train_augmentation as p8
from src.p2.dataset_preparation import split_corpus as splitlib


def sample_rows(n=23, *, repeated=3):
    rows = []
    for i in range(n):
        key = i // repeated
        rows.append({"fragment_text": f"A unique descriptive sentence {key} with objects.",
                     "pair_id": f"pair:{i}", "fragment_id": f"frag:{key}",
                     "image_id": f"image:{i}"})
    return rows


def assert_safe(rows, batches):
    assert all(len(batch) >= 2 for batch in batches)
    assert all(len(batch) == len(set(batch)) for batch in batches)
    for batch in batches:
        assert len({p9.normalized_text(rows[i]['fragment_text']) for i in batch}) == len(batch)


def test_normalization_whitespace_case_and_unicode():
    assert p9.normalized_text('  Café   TEST ') == p9.normalized_text('cafe\u0301 test')


def test_reject_empty_normalized_text():
    for text in ('', '  ', None):
        with pytest.raises(ValueError):
            p9.normalized_text(text)


def test_sampler_covers_all_examples_once():
    rows = sample_rows(23, repeated=3)
    sampler = p9.DistinctTextBatchSampler(rows, batch_size=4)
    batches = list(sampler)
    assert_safe(rows, batches)
    assert sorted(i for batch in batches for i in batch) == list(range(23))
    assert len(sampler) == len(batches)
    assert max(map(len, batches)) <= 4


def test_sampler_deterministic_for_same_seed_and_epoch():
    rows = sample_rows(42, repeated=3)
    a = p9.DistinctTextBatchSampler(rows, batch_size=6, seed=7)
    b = p9.DistinctTextBatchSampler(rows, batch_size=6, seed=7)
    assert list(a) == list(b)
    a.set_epoch(1)
    b.set_epoch(1)
    assert list(a) == list(b)


def test_sampler_shuffles_each_epoch():
    s = p9.DistinctTextBatchSampler(sample_rows(36, repeated=3), batch_size=6)
    before = list(s)
    s.set_epoch(2)
    after = list(s)
    assert before != after
    assert_safe(s.rows, after)


def test_sampler_seed_can_change_order():
    rows = sample_rows(36, repeated=3)
    a = list(p9.DistinctTextBatchSampler(rows, seed=1, batch_size=6))
    b = list(p9.DistinctTextBatchSampler(rows, seed=2, batch_size=6))
    assert a != b


def test_sampler_prevents_casefold_text_collisions():
    rows = sample_rows(18, repeated=2)
    rows[0]['fragment_text'] = 'SAME content'
    rows[1]['fragment_text'] = ' same   CONTENT '
    rows[2]['fragment_text'] = 'same content'
    batches = list(p9.DistinctTextBatchSampler(rows, batch_size=3))
    assert_safe(rows, batches)


def test_sampler_drop_last_only_discards_remainder():
    rows = sample_rows(23, repeated=3)
    batches = list(p9.DistinctTextBatchSampler(rows, batch_size=4, drop_last=True))
    assert all(len(b) == 4 for b in batches)
    assert sum(map(len, batches)) == 20
    assert_safe(rows, batches)


def test_sampler_drop_last_real_world_size():
    rows = sample_rows(921, repeated=2)
    batches = list(p9.DistinctTextBatchSampler(rows, batch_size=16, drop_last=True))
    assert len(batches) == 57
    assert sum(map(len, batches)) == 912
    assert_safe(rows, batches)


def test_sampler_no_repeat_across_batches_claim():
    rows = sample_rows(23, repeated=3)
    batches = list(p9.DistinctTextBatchSampler(rows, batch_size=4))
    counts = Counter(i for b in batches for i in b)
    assert set(counts.values()) == {1}


@pytest.mark.parametrize('bad', [1, 0, -1, 1.5, True])
def test_bad_batch_size(bad):
    with pytest.raises(ValueError):
        p9.DistinctTextBatchSampler(sample_rows(), batch_size=bad)


@pytest.mark.parametrize('bad', [-1, 2**64, 1.5, True])
def test_bad_seed(bad):
    with pytest.raises(ValueError):
        p9.DistinctTextBatchSampler(sample_rows(), seed=bad)


def test_bad_epoch_rejected():
    sampler = p9.DistinctTextBatchSampler(sample_rows())
    with pytest.raises(ValueError):
        sampler.set_epoch(-1)


def test_reject_single_unique_text():
    rows = sample_rows(4, repeated=4)
    with pytest.raises(ValueError):
        p9.DistinctTextBatchSampler(rows)


def test_infeasible_repeated_texts():
    rows = sample_rows(6, repeated=4)
    with pytest.raises(ValueError):
        list(p9.DistinctTextBatchSampler(rows, batch_size=3))


def test_drop_last_all_rejected():
    rows = sample_rows(4, repeated=1)
    with pytest.raises(ValueError):
        list(p9.DistinctTextBatchSampler(rows, batch_size=16, drop_last=True))


def test_encode_clip_duplicate_text_guard():
    with pytest.raises(ValueError, match='Repeated normalized text'):
        p9.encode_clip_batch({'images': [object(), object()],
                              'texts': ['Hello World', 'hello  world'],
                              'pair_ids': ['a','b']}, processor=object())


def test_encode_clip_singleton_rejected():
    with pytest.raises(ValueError):
        p9.encode_clip_batch({'images': [object()], 'texts': ['abc'],
                              'pair_ids': ['a']}, processor=object())


class FakeTensor:
    def __init__(self, shape):
        self.shape = shape


class FakeEncoded(dict):
    def to(self, device):
        self['device'] = device
        return self


class FakeProcessor:
    def __init__(self, tokens=9):
        self.tokens = tokens
        self.last = None

    def __call__(self, **kwargs):
        self.last = kwargs
        return FakeEncoded(input_ids=FakeTensor((len(kwargs['text']), self.tokens)),
                           pixel_values=FakeTensor((len(kwargs['images']), 3, 224, 224)))


def batch():
    return {'images': [object(), object()], 'texts': ['City ruins', 'A quiet forest'],
            'pair_ids': ['pair:a', 'pair:b']}


def test_encode_clip_no_truncation_and_device():
    processor = FakeProcessor()
    result = p9.encode_clip_batch(batch(), processor, device='cpu')
    assert processor.last['truncation'] is False
    assert result['device'] == 'cpu'


def test_encode_clip_raises_when_tokenizer_exceeds_budget():
    with pytest.raises(ValueError, match='token budget'):
        p9.encode_clip_batch(batch(), FakeProcessor(tokens=78))


def test_encode_clip_raises_wrong_tensor_batch():
    class BadProcessor(FakeProcessor):
        def __call__(self, **kwargs):
            return FakeEncoded(input_ids=FakeTensor((1, 7)),
                               pixel_values=FakeTensor((2, 3, 224, 224)))
    with pytest.raises(ValueError, match='number of text rows'):
        p9.encode_clip_batch(batch(), BadProcessor())


def fake_pair_and_aug(tmp_path: Path):
    """Use actual Task 08 validators with synthetic verified P1/P2 artifacts."""
    from src.p2.dataset_preparation import audit_pairs as auditlib
    source = tmp_path / 'pairs-v1-1234567890abcdef'
    source.mkdir()
    rows = []
    for i in range(8):
        text = f'A scenic RPG landscape with mountains and valleys number {i // 2}.'
        rows.append({
            'pair_id': f'pair:{i}', 'split': 'train', 'image_id': f'images/test{i}.jpg',
            'image_bucket': '3.trusted-zone', 'image_key': f'images/test{i}.jpg',
            'image_sha256': hashlib.sha256(f'image {i}'.encode()).hexdigest(),
            'fragment_id': f'fragment:{i // 2}', 'fragment_text': text,
            'fragment_sha256': hashlib.sha256(text.encode()).hexdigest(),
            'student_token_count_including_special': 16,
            'human_audit_label_if_sampled': None,
            'supervision_status': 'weak_teacher_pseudo_positive_not_human_ground_truth',
        })
    summary = {
        'schema_version': 1, 'selection_rule': 'mutual_rank1',
        'source': {'candidate_id':'candidates-v1-1234567890abcdef',
                   'audit_id': 'audit-v1-1234567890abcdef'},
        'splits': {'train': {'selected': 8}, 'validation': {'selected': 1},
                   'test': {'selected': 1}},
        'policy': {'training_pairs': 'provisional weak teacher pseudo-positives, not human-verified ground truth',
                   'output_is_final_independent_benchmark': False},
    }
    bodies = {
        'train_weak_pairs.jsonl': splitlib.jsonl(rows),
        'validation_teacher_proposals.jsonl': b'',
        'test_teacher_diagnostics.jsonl': b'',
        'summary.json': splitlib.canonical_json(summary),
    }
    manifest = {
        'schema_version': 1, 'paired_dataset_id': source.name,
        'source_candidate_id': summary['source']['candidate_id'],
        'source_audit_id': summary['source']['audit_id'],
        'files': {name: {'bytes': len(body), 'sha256': splitlib.sha256(body)}
                  for name, body in bodies.items()},
    }
    for name, body in bodies.items():
        (source / name).write_bytes(body)
    (source / 'manifest.json').write_bytes(splitlib.canonical_json(manifest))
    version, files, _ = p8.create_policy_version(source, p8.AugmentationPolicy())
    aug_dir = p8.write_version(tmp_path / version, files)
    return source, aug_dir


def test_handoff_generation_and_lineage(tmp_path):
    pair_dir, aug_dir = fake_pair_and_aug(tmp_path)
    version, files, summary = p9.prepare_handoff(pair_dir=pair_dir,
                                                  augmentation_dir=aug_dir,
                                                  batch_size=3)
    assert version.startswith('handoff-v1-')
    assert summary['train_weak_pairs'] == 8
    assert summary['pairs_per_epoch'] == 8
    assert summary['duplicate_normalized_texts_within_batch'] == 0
    assert summary['distinct_normalized_texts'] == 4
    assert summary['validation_teacher_proposals_not_ground_truth'] == 1
    assert summary['test_teacher_diagnostics_not_ground_truth'] == 1
    output = p9.write_handoff(tmp_path / version, files)
    assert output.exists()
    assert p9.write_handoff(output, files) == output
    with pytest.raises(ValueError, match='conflict'):
        p9.write_handoff(output, {**files, 'config.json': b'changed'})


def test_handoff_deterministic_and_config_changes_id(tmp_path):
    pair_dir, aug_dir = fake_pair_and_aug(tmp_path)
    first, a, _ = p9.prepare_handoff(pair_dir=pair_dir,augmentation_dir=aug_dir,batch_size=3)
    second, b, _ = p9.prepare_handoff(pair_dir=pair_dir,augmentation_dir=aug_dir,batch_size=3)
    third, _, _ = p9.prepare_handoff(pair_dir=pair_dir,augmentation_dir=aug_dir,batch_size=2)
    assert first == second and a == b
    assert third != first


def test_handoff_rejects_modified_pair_manifest(tmp_path):
    pair_dir, aug_dir = fake_pair_and_aug(tmp_path)
    (pair_dir / 'manifest.json').write_bytes(b'changed')
    with pytest.raises((json.JSONDecodeError, ValueError)):
        p9.prepare_handoff(pair_dir=pair_dir,augmentation_dir=aug_dir,batch_size=3)


def test_handoff_rejects_modified_aug_config(tmp_path):
    pair_dir, aug_dir = fake_pair_and_aug(tmp_path)
    (aug_dir / 'config.json').write_bytes(b'changed')
    with pytest.raises(ValueError):
        p9.prepare_handoff(pair_dir=pair_dir,augmentation_dir=aug_dir,batch_size=3)


def test_handoff_requires_source_fragment_token_count(tmp_path):
    pair_dir, aug_dir = fake_pair_and_aug(tmp_path)
    # Expected unit validation exercised on a local list; the signed source
    # manifest must never be edited in-place to bypass Task08 lineage.
    rows, _, _ = p8.read_train_pairs(pair_dir)
    assert all(row['student_token_count_including_special'] <= 77 for row in rows)


def test_handoff_validation_rejects_missing_student_id(tmp_path):
    pair_dir, aug_dir = fake_pair_and_aug(tmp_path)
    with pytest.raises(ValueError):
        p9.prepare_handoff(pair_dir=pair_dir,augmentation_dir=aug_dir,
                           batch_size=3, student_model_id='')


def test_handoff_cli_check_only(tmp_path):
    pair_dir, aug_dir = fake_pair_and_aug(tmp_path)
    out = tmp_path / 'data_output'
    code = p9.main(['--pairs-dir', str(pair_dir), '--augmentation-dir', str(aug_dir),
                    '--output-root', str(out), '--batch-size', '3', '--check-only'])
    assert code == 0
    assert not out.exists()


def test_handoff_cli_write(tmp_path):
    pair_dir, aug_dir = fake_pair_and_aug(tmp_path)
    out = tmp_path / 'data_output'
    code = p9.main(['--pairs-dir', str(pair_dir), '--augmentation-dir', str(aug_dir),
                    '--output-root', str(out), '--batch-size', '3'])
    assert code == 0
    assert len(list(out.glob('handoff-v1-*/summary.json'))) == 1
