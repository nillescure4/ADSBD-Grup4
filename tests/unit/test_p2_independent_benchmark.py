import json
from pathlib import Path
import pytest
from src.p2.evaluation import independent_benchmark as b
from src.p2.evaluation.retrieval_metrics import evaluate_aligned_embeddings


def fixture_split(tmp_path, n=10, images_per_group=2):
    folder = tmp_path / 'splits' / 'split-v1-1234567890abcdef'
    folder.mkdir(parents=True)
    images = []
    for game in range(1, n+1):
        for ix in range(images_per_group):
            key = f'images/{game}_{ix}.jpg'
            images.append({'image_id': key, 'trusted_bucket':'trusted',
                           'trusted_object_key':key,'trusted_object_sha256':f'{game:064x}',
                           'game_id': game, 'group_id': f'game:{game}',
                           'eligible_for_grouped_split': True})
    source = {'test_images.jsonl': b.jsonl_bytes(images),
              'summary.json': b.json_bytes({'source_corpus_id': 'corpus',
                                           'splits': {'test': {'images': len(images)}}})}
    files = b.make_files(source,key='split_id',version=folder.name,extra={'source_corpus_id':'corpus'})
    b.store_immutable(folder,files)
    return folder


def test_sample_is_teacher_independent_and_distinct_games(tmp_path):
    split = fixture_split(tmp_path)
    a, sm, sha = b.sample_test_images(split,count=7,seed=42)
    z, _, _ = b.sample_test_images(split,count=7,seed=42)
    assert a == z
    assert len({r['group_id'] for r in a}) == 7
    assert all(r['source_split'] == 'test' for r in a)
    assert all('text' not in r and 'jina' not in r for r in a)
    assert len(sha) == 64
    assert sm['split_id'] == split.name


def test_sample_seed_changes_selection(tmp_path):
    split=fixture_split(tmp_path,n=20)
    a,_,_=b.sample_test_images(split,count=5,seed=42)
    c,_,_=b.sample_test_images(split,count=5,seed=43)
    assert {r['image_id'] for r in a} != {r['image_id'] for r in c}

@pytest.mark.parametrize('bad', [0,-1,201])
def test_bad_sample_count(tmp_path,bad):
    with pytest.raises(ValueError):
        b.sample_test_images(fixture_split(tmp_path),count=bad,seed=42)


def test_count_above_groups_rejected(tmp_path):
    with pytest.raises(ValueError,match='distinct test games'):
        b.sample_test_images(fixture_split(tmp_path,n=5),count=6,seed=42)


def test_prepare_idempotent_and_tamper_detected(tmp_path):
    split=fixture_split(tmp_path)
    folder, s=b.prepare(split,tmp_path/'sample',count=4)
    again, _=b.prepare(split,tmp_path/'sample',count=4)
    assert again==folder
    assert s['teacher_candidates_used'] is False
    (folder/'sample.jsonl').write_text('tamper')
    with pytest.raises(ValueError, match='changed|overwrite'):
        b.prepare(split,tmp_path/'sample',count=4)
    with pytest.raises(ValueError,match='changed'):
        b.read_sample(folder)


def test_reviewer_validation():
    for value in ('../bad','bad/name','bad name','','x'*49):
        with pytest.raises(ValueError):
            b.reviewer_name(value)
    assert b.reviewer_name('reviewer1')=='reviewer1'


def make_caption(i):
    return f'A detailed game scene shows a person standing beside tall stone ruins number {i}.'


def test_annotations_and_export(tmp_path):
    split=fixture_split(tmp_path,n=12)
    folder,_=b.prepare(split,tmp_path/'samples',count=6)
    rows, summary, sha=b.read_sample(folder)
    annotroot=tmp_path/'annotations'
    for i,r in enumerate(rows):
        b.save_annotation(folder,'reviewer1',r['sample_id'],status='captioned',
                          caption=make_caption(i),visual_type='gameplay',root=annotroot)
    review=b.read_annotations(folder,'reviewer1',sha,rows,root=annotroot)
    assert len(review)==6
    out,report=b.export_benchmark(folder,'reviewer1',tmp_path/'benchmarks',annotations_root=annotroot,min_captioned=6)
    assert report['human_captioned']==6
    assert report['teacher_candidate_pairs_used'] is False
    mf,files,hash=b.checked_version(out,key='benchmark_id',prefix='eval',required={'pairs.jsonl','eval_captions.jsonl','eval_images.jsonl','summary.json'})
    assert len(b.load_jsonl(files['eval_images.jsonl'],filename='eval_images.jsonl'))==6
    assert len(b.load_jsonl(files['eval_captions.jsonl'],filename='eval_captions.jsonl'))==6
    assert len(b.load_jsonl(files['pairs.jsonl'],filename='pairs.jsonl'))==6
    again,_=b.export_benchmark(folder,'reviewer1',tmp_path/'benchmarks',annotations_root=annotroot,min_captioned=6)
    assert again==out


def test_export_requires_all_reviewed(tmp_path):
    split=fixture_split(tmp_path)
    folder,_=b.prepare(split,tmp_path/'samples',count=3)
    with pytest.raises(ValueError,match='Incomplete'):
        b.export_benchmark(folder,'reviewer1',tmp_path/'out',annotations_root=tmp_path/'annotations',min_captioned=1)


def test_unusable_reason_required(tmp_path):
    split=fixture_split(tmp_path)
    folder,_=b.prepare(split,tmp_path/'samples',count=3)
    rows,_,_=b.read_sample(folder)
    with pytest.raises(ValueError,match='requires'):
        b.save_annotation(folder,'reviewer1',rows[0]['sample_id'],status='unusable',
                          caption='',visual_type='unknown',notes='bad',root=tmp_path/'annotations')


def test_duplicate_caption_rejected(tmp_path):
    split=fixture_split(tmp_path)
    folder,_=b.prepare(split,tmp_path/'samples',count=3)
    rows,_,_=b.read_sample(folder)
    for r in rows:
        b.save_annotation(folder,'reviewer1',r['sample_id'],status='captioned',
                          caption=make_caption(1),visual_type='unknown',root=tmp_path/'annotations')
    with pytest.raises(ValueError,match='Repeated caption'):
        b.export_benchmark(folder,'reviewer1',tmp_path/'out',annotations_root=tmp_path/'annotations',min_captioned=1)


def test_annotations_manifest_binding(tmp_path):
    split=fixture_split(tmp_path)
    folder,_=b.prepare(split,tmp_path/'samples',count=3)
    rows,_,sha=b.read_sample(folder)
    root=tmp_path/'annotations'
    b.save_annotation(folder,'reviewer1',rows[0]['sample_id'],status='captioned',
                      caption=make_caption(1),visual_type='unknown',root=root)
    path=b.annotations_path(folder,'reviewer1',root=root)
    item=json.loads(path.read_text().splitlines()[0])
    item['sample_manifest_sha256']='0'*64
    path.write_bytes(b.jsonl_bytes([item]))
    with pytest.raises(ValueError,match='does not match'):
        b.read_annotations(folder,'reviewer1',sha,rows,root=root)


def test_caption_validation(tmp_path):
    folder,_=b.prepare(fixture_split(tmp_path),tmp_path/'samples',count=2)
    rows,_,_=b.read_sample(folder)
    with pytest.raises(ValueError,match='6-35 words'):
        b.save_annotation(folder,'reviewer1',rows[0]['sample_id'],status='captioned',
                          caption='A scene.',visual_type='gameplay',root=tmp_path/'annotations')


def test_metrics_perfect():
    import numpy as np
    a=np.eye(6)
    result=evaluate_aligned_embeddings(a,a)
    assert result['image_to_text']['recall_at_1']==1
    assert result['text_to_image']['mrr']==1
    assert result['gallery_size']==6


def test_metrics_swapped():
    import numpy as np
    a=np.eye(6)
    bvec=a[[1,0,2,3,4,5]]
    result=evaluate_aligned_embeddings(a,bvec)
    assert result['image_to_text']['recall_at_1']==4/6
    assert result['text_to_image']['recall_at_1']==4/6

@pytest.mark.parametrize('a,bb', [([[1,0]],[[1,0]]), ([[0,0],[1,0]],[[1,0],[0,1]]), ([[1,0],[1,0]],[[1,0]]), ([[float('nan'),0],[1,0]],[[1,0],[0,1]])])
def test_bad_embeddings(a,bb):
    with pytest.raises(ValueError):
        evaluate_aligned_embeddings(a,bb)
