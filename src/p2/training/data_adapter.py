"""Task 09: versioned CLIP training-data handoff from Tasks 07 and 08.

This module does NOT train a model and does NOT create evaluation ground truth.
All rows are weak Jina pseudo-positive TRAIN pairs. Images are fetched from
Trusted MinIO by the verified Task 08 dataset and augmented only at access time.

Usage (from repository root)::

    python -m src.p2.training.data_adapter --check-only
    python -m src.p2.training.data_adapter
    python -m src.p2.training.data_adapter --smoke-batch --batch-size 4

Integration with an existing CLIP fine-tuning loop::

    from transformers import CLIPProcessor
    from src.p2.training.data_adapter import create_train_dataloader, encode_clip_batch

    ds, sampler, loader = create_train_dataloader(
        pair_dir=PAIR_VERSION_DIR, augmentation_dir=AUGMENTATION_VERSION_DIR,
        batch_size=16, seed=42, num_workers=0,
    )
    processor = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
    for epoch in range(NUM_EPOCHS):
        ds.set_epoch(epoch)
        sampler.set_epoch(epoch)
        for raw_batch in loader:
            inputs = encode_clip_batch(raw_batch, processor, device=DEVICE)
            # Trainer owns model, optimizer and loss, including any multi-positive policy.

The distinct-text sampler prevents exactly identical/normalized text appearing
multiple times in one batch; it cannot detect all semantically similar text,
and is NOT a substitute for multi-positive-aware losses when appropriate.
A new DataLoader iterator is required after set_epoch; persistent workers are
intentionally disabled to avoid stale epoch state under Windows multiprocessing.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import ceil
from pathlib import Path
import random
import re
from typing import Any, Iterator, Sequence
import unicodedata

from src.p2.augmentation import train_augmentation as aug
from src.p2.dataset_preparation import audit_pairs as auditlib
from src.p2.dataset_preparation import split_corpus as splitlib

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = PROJECT_ROOT / 'data/p2/training_inputs'
VERSION_NAME = re.compile(r'handoff-v1-[0-9a-f]{16}\Z')


def normalized_text(text: str) -> str:
    """Strictly a within-batch duplicate guard, never a positive-pair label."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Every training pair must contain nonempty fragment text')
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


class DistinctTextBatchSampler:
    """Seeded batches covering each pair once, without repeated normalized text.

    Because the student may use the standard single-positive CLIP loss, identical
    text in a batch could create false negatives. The sampler balances examples
    across batches and refuses configurations that cannot avoid this collision.
    """

    def __init__(self, rows: Sequence[dict[str, Any]], *, batch_size: int = 16,
                 seed: int = 42, drop_last: bool = False):
        if type(batch_size) is not int or batch_size < 2:
            raise ValueError('batch_size must be an integer >= 2 for contrastive CLIP')
        if type(seed) is not int or seed < 0 or seed > 2**63 - 1:
            raise ValueError('seed must be an integer between 0 and 2**63 - 1')
        if type(drop_last) is not bool:
            raise ValueError('drop_last must be bool')
        if not rows:
            raise ValueError('No training pairs available')
        self.rows = rows
        self.batch_size = batch_size
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0
        self.text_keys = [normalized_text(row['fragment_text']) for row in rows]
        if len(set(self.text_keys)) < 2:
            raise ValueError('At least two distinct training texts are required')
        self._cached_epoch: int | None = None
        self._cached_batches: list[list[int]] | None = None

    def set_epoch(self, epoch: int) -> None:
        if type(epoch) is not int or epoch < 0:
            raise ValueError('epoch must be a nonnegative integer')
        self.epoch = epoch
        self._cached_epoch = None
        self._cached_batches = None

    def _make_batches(self) -> list[list[int]]:
        if self._cached_epoch == self.epoch and self._cached_batches is not None:
            return self._cached_batches
        epoch_seed = int.from_bytes(hashlib.sha256(
            f'p2-distinct-text-v1|{self.seed}|{self.epoch}'.encode('utf-8')
        ).digest()[:8], 'big')
        rng = random.Random(epoch_seed)
        groups: dict[str, list[int]] = defaultdict(list)
        for idx, key in enumerate(self.text_keys):
            groups[key].append(idx)
        for indices in groups.values():
            rng.shuffle(indices)
        keys = list(groups)
        rng.shuffle(keys)
        keys.sort(key=lambda key: -len(groups[key]))  # randomized tie ordering

        total = len(self.rows)
        if self.drop_last:
            nbins = total // self.batch_size
            if nbins == 0:
                raise ValueError('drop_last would discard all batches')
            remove = total - nbins * self.batch_size
            # Remove exactly the incomplete-batch remainder (not many partially
            # filled balanced bins), favouring over-represented text groups.
            mandatory = sum(max(0, len(v) - nbins) for v in groups.values())
            if mandatory > remove:
                raise ValueError('Cannot form complete duplicate-free batches')
            for key in keys:
                while len(groups[key]) > nbins:
                    groups[key].pop()
                    remove -= 1
            while remove:
                candidates = [key for key in keys if groups[key]]
                top = max(len(groups[key]) for key in candidates)
                key = rng.choice([key for key in candidates if len(groups[key]) == top])
                groups[key].pop()
                remove -= 1
        else:
            nbins = ceil(total / self.batch_size)
        if max(map(len, groups.values())) > nbins:
            raise ValueError('Batch size too large for repeated texts; reduce --batch-size')
        batches: list[list[int]] = [[] for _ in range(nbins)]
        keys_by_batch: list[set[str]] = [set() for _ in range(nbins)]

        for key in keys:
            for idx in groups[key]:
                available = [b for b in range(nbins)
                             if len(batches[b]) < self.batch_size and key not in keys_by_batch[b]]
                if not available:
                    raise ValueError('Cannot produce duplicate-free batches; reduce --batch-size')
                min_fill = min(len(batches[b]) for b in available)
                least_filled = [b for b in available if len(batches[b]) == min_fill]
                target = rng.choice(least_filled)
                batches[target].append(idx)
                keys_by_batch[target].add(key)

        for batch in batches:
            rng.shuffle(batch)
        rng.shuffle(batches)
        if self.drop_last:
            if any(len(batch) != self.batch_size for batch in batches):
                raise AssertionError('drop_last did not form full batches')
        elif any(len(batch) < 2 for batch in batches):
            raise ValueError('A singleton CLIP batch would result; use drop_last or adjust batch_size')
        if any(len({self.text_keys[i] for i in batch}) != len(batch) for batch in batches):
            raise AssertionError('The sampler generated an unsafe repeated-text batch')
        self._cached_epoch = self.epoch
        self._cached_batches = batches
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from (list(batch) for batch in self._make_batches())

    def __len__(self) -> int:
        return len(self._make_batches())


def create_train_dataloader(*, pair_dir: Path, augmentation_dir: Path,
                            batch_size: int = 16, seed: int = 42,
                            num_workers: int = 0, drop_last: bool = False,
                            client: Any | None = None):
    """Return (Task08 dataset, distinct-text sampler, torch DataLoader).

    Torch is imported lazily so manifest checks and unit tests need no GPU or
    model weights. On Windows prefer num_workers=0 for predictable MinIO I/O.
    """
    if type(num_workers) is not int or num_workers < 0:
        raise ValueError('num_workers must be a nonnegative integer')
    from torch.utils.data import DataLoader

    ds = aug.P2TrainPairDataset(pair_dir=pair_dir, augmentation_dir=augmentation_dir,
                                client=client)
    sampler = DistinctTextBatchSampler(ds.rows, batch_size=batch_size, seed=seed,
                                       drop_last=drop_last)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=num_workers,
                        collate_fn=aug.collate_pil_pairs, persistent_workers=False)
    return ds, sampler, loader


def encode_clip_batch(batch: dict[str, list[Any]], processor: Any,
                      *, device: str | None = None, max_text_tokens: int = 77) -> Any:
    """Encode a Task08 PIL/text batch for CLIP, fail if the text is truncated.

    This is preprocessing only: it does not calculate loss, run a model or
    promise that teacher pseudo-labels are independent evaluation truth.
    """
    if type(max_text_tokens) is not int or max_text_tokens < 2:
        raise ValueError('max_text_tokens must be >= 2')
    images, texts = batch.get('images'), batch.get('texts')
    pair_ids = batch.get('pair_ids')
    if (not isinstance(images, list) or not isinstance(texts, list)
        or not isinstance(pair_ids, list) or not len(images) == len(texts) == len(pair_ids)
        or len(images) < 2 or len(set(pair_ids)) != len(pair_ids)):
        raise ValueError('Expected at least two distinct training image/text pairs')
    if len({normalized_text(text) for text in texts}) != len(texts):
        raise ValueError('Repeated normalized text in CLIP contrastive batch')
    # Model-specific processor prepares image pixels, tokens and attention masks.
    encoded = processor(text=texts, images=images, padding=True,
                        truncation=False, return_tensors='pt')
    if 'input_ids' not in encoded or 'pixel_values' not in encoded:
        raise ValueError('CLIP processor must provide input_ids and pixel_values')
    if encoded['input_ids'].shape[0] != len(texts):
        raise ValueError('CLIP processor returned the wrong number of text rows')
    if encoded['pixel_values'].shape[0] != len(images):
        raise ValueError('CLIP processor returned the wrong number of images')
    if encoded['input_ids'].shape[1] > max_text_tokens:
        raise ValueError('Text exceeds student CLIP token budget: refusing truncation')
    if device is not None:
        encoded = encoded.to(device)
    return encoded


def resolve_sources(*, pair_dir: Path | None, augmentation_dir: Path | None
                   ) -> tuple[Path, Path]:
    pairs = auditlib.resolve_version(pair_dir, aug.PAIRS_ROOT, 'pairs-v1-*', 'pairs')
    augmentation = auditlib.resolve_version(augmentation_dir, aug.AUGMENTATION_ROOT,
                                            'augmentation-v1-*', 'augmentation')
    return pairs, augmentation


def prepare_handoff(*, pair_dir: Path, augmentation_dir: Path, batch_size: int,
                    seed: int = 42, drop_last: bool = False,
                    student_model_id: str = 'openai/clip-vit-base-patch32'
                   ) -> tuple[str, dict[str, bytes], dict[str, Any]]:
    if not isinstance(student_model_id, str) or not student_model_id.strip():
        raise ValueError('student_model_id is required')
    policy = aug.load_policy_version(augmentation_dir, pair_dir)
    rows, pair_summary, pair_manifest_sha = aug.read_train_pairs(pair_dir,
                                              expected_bucket='3.trusted-zone')
    sampler = DistinctTextBatchSampler(rows, batch_size=batch_size,
                                       seed=seed, drop_last=drop_last)
    batches = list(sampler)
    used = {idx for batch in batches for idx in batch}
    all_idx = set(range(len(rows)))
    if not drop_last and used != all_idx:
        raise ValueError('Sampler did not cover every training pair')
    if len(used) != sum(map(len, batches)):
        raise ValueError('Sampler repeated an image/pair within one epoch')
    student_tokens = [row.get('student_token_count_including_special') for row in rows]
    if any(type(n) is not int or n < 2 or n > 77 for n in student_tokens):
        raise ValueError('Unexpected student token counts in Task 07 pairs')
    aug_manifest_sha = hashlib.sha256((augmentation_dir / 'manifest.json').read_bytes()).hexdigest()
    text_counter = Counter(normalized_text(row['fragment_text']) for row in rows)
    distinct_texts = len(text_counter)
    repeated_texts = sum(v > 1 for v in text_counter.values())
    config = {
        'schema_version': 1,
        'source_pairs_id': pair_dir.name,
        'source_pairs_manifest_sha256': pair_manifest_sha,
        'source_augmentation_id': augmentation_dir.name,
        'source_augmentation_manifest_sha256': aug_manifest_sha,
        'student_model_id_provisional': student_model_id,
        'student_model_revision': None,
        'train_data_only': True,
        'train_weak_pair_count': len(rows),
        'sampler': {'name': 'distinct_normalized_text_v1', 'batch_size': batch_size,
                    'seed': seed, 'drop_last': drop_last,
                    'shuffle_per_epoch': True, 'no_normalized_text_repeat_within_batch': True},
        'images': 'read Trusted MinIO with SHA256 verification and online augmentation',
        'augmentation': 'Task 08 immutable policy with epoch and pair-specific seed',
        'evaluation': 'independent human-annotated validation/test retrieval benchmark required',
        'model_training_performed': False,
    }
    summary = {
        'schema_version': 1, 'source_pairs_id': pair_dir.name,
        'source_augmentation_id': augmentation_dir.name,
        'train_weak_pairs': len(rows),
        'unique_images': len({row['image_id'] for row in rows}),
        'distinct_fragment_ids': len({row['fragment_id'] for row in rows}),
        'distinct_normalized_texts': distinct_texts,
        'normalized_texts_reused': repeated_texts,
        'batch_size': batch_size, 'drop_last': drop_last,
        'batches_per_epoch': len(batches),
        'pairs_per_epoch': len(used),
        'batch_sizes_min': min(map(len, batches)),
        'batch_sizes_max': max(map(len, batches)),
        'duplicate_normalized_texts_within_batch': 0,
        'source_training_status': pair_summary['policy']['training_pairs'],
        'augmentation_policy': policy.__dict__,
        'model_training_performed': False,
        'validation_teacher_proposals_not_ground_truth': pair_summary['splits']['validation']['selected'],
        'test_teacher_diagnostics_not_ground_truth': pair_summary['splits']['test']['selected'],
        'warning': 'Weak teacher-selected pseudo-positives; no independent model evaluation yet',
    }
    files = {'config.json': splitlib.canonical_json(config),
             'summary.json': splitlib.canonical_json(summary)}
    identity = {'schema_version': 1,
                'sources': [pair_dir.name, pair_manifest_sha,
                            augmentation_dir.name, aug_manifest_sha],
                'files': {name: splitlib.sha256(body) for name, body in sorted(files.items())}}
    version_id = 'handoff-v1-' + splitlib.sha256(splitlib.canonical_json(identity))[:16]
    files['manifest.json'] = splitlib.canonical_json({
        'schema_version': 1, 'handoff_id': version_id,
        'source_pairs_id': pair_dir.name,
        'source_augmentation_id': augmentation_dir.name,
        'immutable': True,
        'files': {name: {'bytes': len(body), 'sha256': splitlib.sha256(body)}
                  for name, body in sorted(files.items())},
    })
    return version_id, files, summary


def write_handoff(directory: Path, files: dict[str, bytes]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name in sorted(name for name in files if name != 'manifest.json') + ['manifest.json']:
        path = directory / name
        if path.exists():
            if path.read_bytes() != files[name]:
                raise ValueError(f'Immutable handoff conflict: {path}')
        else:
            auditlib.atomic_write(path, files[name])
    return directory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs-dir', type=Path, help='Explicit Task 07 pairs-v1-* folder')
    parser.add_argument('--augmentation-dir', type=Path,
                        help='Explicit Task 08 augmentation-v1-* folder')
    parser.add_argument('--output-root', type=Path, default=OUTPUT_ROOT)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--drop-last', action='store_true')
    parser.add_argument('--student-model-id', default='openai/clip-vit-base-patch32')
    parser.add_argument('--check-only', action='store_true', help='Verify manifests and batches only')
    parser.add_argument('--smoke-batch', action='store_true',
                        help='Load first batch of real images from MinIO; no model training')
    parser.add_argument('--smoke-processor', action='store_true',
                        help='Also tokenize+preprocess smoke batch with CLIPProcessor (needs model config)')
    args = parser.parse_args(argv)
    try:
        if args.check_only and (args.smoke_batch or args.smoke_processor):
            raise ValueError('--check-only cannot be combined with --smoke-batch')
        if args.smoke_processor and not args.smoke_batch:
            raise ValueError('--smoke-processor requires --smoke-batch')
        pair_dir, aug_dir = resolve_sources(pair_dir=args.pairs_dir,
                                            augmentation_dir=args.augmentation_dir)
        version_id, files, summary = prepare_handoff(
            pair_dir=pair_dir, augmentation_dir=aug_dir,
            batch_size=args.batch_size, seed=args.seed,
            drop_last=args.drop_last, student_model_id=args.student_model_id)
        print('P2 Task 09: training data handoff (TRAIN-only)')
        print('Task 07 pairs:', pair_dir.name)
        print('Task 08 augmentation:', aug_dir.name)
        print('Weak train pairs:', summary['train_weak_pairs'])
        print('Distinct fragments:', summary['distinct_fragment_ids'])
        print('Distinct normalized texts:', summary['distinct_normalized_texts'])
        print('Batches per epoch:', summary['batches_per_epoch'])
        print('Pair rows per epoch:', summary['pairs_per_epoch'])
        print('Handoff version:', version_id)
        if args.check_only:
            print('CHECK ONLY: no file writes, MinIO reads, or model weights')
            return 0
        output = write_handoff(args.output_root / version_id, files)
        print('Versioned handoff:', output)
        if args.smoke_batch:
            ds, sampler, loader = create_train_dataloader(
                pair_dir=pair_dir, augmentation_dir=aug_dir,
                batch_size=args.batch_size, seed=args.seed, num_workers=0,
                drop_last=args.drop_last)
            ds.set_epoch(0)
            sampler.set_epoch(0)
            batch = next(iter(loader))
            print('SMOKE: verified images:', len(batch['images']))
            print('SMOKE: distinct texts:', len({normalized_text(t) for t in batch['texts']}))
            print('SMOKE: PIL image modes:', sorted(set(img.mode for img in batch['images'])))
            if args.smoke_processor:
                from transformers import CLIPProcessor
                processor = CLIPProcessor.from_pretrained(args.student_model_id)
                encoded = encode_clip_batch(batch, processor)
                print('SMOKE: CLIP text tensor shape:', tuple(encoded['input_ids'].shape))
                print('SMOKE: CLIP pixel tensor shape:', tuple(encoded['pixel_values'].shape))
        return 0
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        print(f'ERROR: {exc}')
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
