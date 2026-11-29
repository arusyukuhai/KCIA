"""Regression: all-splits means all lazy streams, not a missing split named 'all'."""
from types import SimpleNamespace
import itertools
import pytest

from patchlib.hf_all_splits_v15036 import ALL_SPLITS, AllSplitStream
from patchlib.hf_datasets import rows_from_room
from patchlib.hf_mixed_datasets_v68 import HFRowCycle, source_spec
from patchlib.hf_preflight_v15034 import dataset_variants, check_pt_sources
from patchlib.room_manifest import make_hf_manifest

REV='a'*40

class Stream:
    def __init__(self,rows): self.rows=rows
    def shuffle(self,**kwargs): return self
    def __iter__(self):return iter(self.rows)


def source(split=ALL_SPLITS):
    return {'repo':'org/corpus','revision':REV,'config':'default','split':split,
            'columns':{'text':'text'},'weight':1.0}


def test_all_splits_are_lazily_loaded_without_a_special_hf_split_name():
    splits={f'train_{i:02d}':Stream([{'text':f'shard-{i}'}]) for i in range(1,11)}
    calls=[]
    def factory(**kwargs):
        calls.append(kwargs)
        return splits if kwargs['split'] is None else splits[kwargs['split']]
    m=make_hf_manifest('org/model','main',[source()])
    rows=rows_from_room(m,loader=factory,peer_id='alpha')
    produced=[next(rows)['text'] for _ in range(250)]
    assert set(produced)=={f'shard-{i}' for i in range(1,11)}
    assert calls==[{'path':'org/corpus','revision':REV,'split':None,'streaming':True,'name':'default'}]
    replay=rows_from_room(m,loader=factory,peer_id='alpha')
    assert produced[:25]==[next(replay)['text'] for _ in range(25)]


def test_all_splits_skip_empty_but_fail_when_all_empty():
    stream=AllSplitStream({'empty':Stream([]),'useful':Stream([{'text':'ok'}])},seed=5)
    assert all(next(stream)['text']=='ok' for _ in range(20))
    with pytest.raises(ValueError,match='empty'):
        next(AllSplitStream({'a':Stream([]),'b':Stream([])},seed=5))
    with pytest.raises(ValueError,match='複数Split'):
        AllSplitStream(Stream([{'text':'oops'}]))


def test_single_split_legacy_behavior_is_unchanged():
    calls=[]
    def loader(**opts):
        calls.append(opts)
        return Stream([{'text':'only'}])
    m=make_hf_manifest('org/model','main',[source('train_07')])
    assert next(rows_from_room(m,loader=loader))['text']=='only'
    assert calls[0]['split']=='train_07'


def test_sft_ppo_all_splits_streams_without_loading_rows_in_memory():
    for role in ('sft','ppo'):
        prefix=role+'_hf_'
        values={prefix+'repo':'org/corpus',prefix+'revision':REV,
                prefix+'config':'default',prefix+'split':ALL_SPLITS,
                prefix+'prompt_column':'prompt',
                prefix+('response' if role=='sft' else 'reference')+'_column':'answer'}
        spec=source_spec(SimpleNamespace(**values),role)
        calls=[]
        def factory(repo,**opts):
            calls.append(opts)
            return {'train_01':Stream([{'prompt':'A','answer':'one'}]),
                    'train_02':Stream([{'prompt':'B','answer':'two'}])}
        cycle=HFRowCycle(spec,role,dataset_factory=factory)
        seen={cycle.next()['prompt'] for _ in range(64)}
        assert seen=={'A','B'}
        assert calls[0]['split'] is None
        cycle.close()


class OldHub:
    """huggingface_hub 1.16: method doesn't accept `revision` kwarg."""
    def __init__(self, head=REV):self.head=head
    def dataset_info(self,repo,revision=None):
        return SimpleNamespace(sha=REV if revision else self.head)
    def list_dataset_parquet_files(self,repo):
        return [SimpleNamespace(config='default',split=f'train_{i:02d}') for i in range(1,11)]


def test_hub_v1_client_mismatch_fixed_and_preflight_accepts_all():
    api=OldHub()
    variants=dataset_variants('org/corpus',REV,api=api)
    assert len(variants)==10
    assert check_pt_sources([source()],api=api)['ok']
    bad=check_pt_sources([source('train')],api=api)
    assert not bad['ok'] and 'train_01' in str(bad['errors'])


def test_old_pinned_revision_does_not_trust_new_head_metadata():
    api=OldHub(head='b'*40)
    assert dataset_variants('org/corpus',REV,api=api)==[]
    result=check_pt_sources([source()],api=api)
    assert result['ok'] and result['warnings']
