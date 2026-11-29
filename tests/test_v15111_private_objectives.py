from types import SimpleNamespace
from pathlib import Path
import pytest
from patchlib.peer_datasets import resolve, retire_local_pair
from patchlib.room_training_v119 import shared_policy, canonical_training
from patchlib.room_manifest import make_hf_manifest, manifest_digest, validate_manifest
from patchlib.mix_gui_v66 import atomic_json
from patchlib.mixed_policy_v110 import actor_genesis_policy, validate_args, spec
from patchlib.webview_controller import WebviewController
from patchlib.webview_gui import compose_html
from test_v15065_peer_datasets import PT, ROOM, manifest, custom


def pt_room():
    return make_hf_manifest('example/model','main',[PT])


def sft_custom():
    return {'mode':'custom','fields':{'sft_hf_repo':'example/private-sft','sft_hf_revision':'e'*40}}


@pytest.mark.parametrize('algorithm',['ppo','grpo'])
def test_pt_room_private_objectives_keep_genesis(algorithm):
    m=pt_room();digest=manifest_digest(m)
    rl={**custom(),'algorithm':algorithm}
    mix=resolve(m,{'sft':sft_custom(),'ppo':rl})
    assert mix['enabled'] and mix['rl_algorithm']==algorithm
    assert mix['sft_hf_repo']=='example/private-sft' and mix['ppo_hf_repo']=='example/private'
    args=SimpleNamespace(**mix,peer_local_objectives=True,_allow_pt_only=True,input_map='',hf_task='causal-lm')
    validate_args(args)
    assert spec(args) is not None
    assert actor_genesis_policy(args,m) is None
    assert manifest_digest(m)==digest
    assert not resolve(m,{'sft':{'mode':'off'},'ppo':{'mode':'off'}})['enabled']


def test_sft_only_room_can_add_grpo_without_genesis_change():
    m=pt_room();m['training']=canonical_training({'enabled':True,'sft_hf_repo':'example/sft','sft_hf_revision':'b'*40,'ppo_weight':0.})
    m=validate_manifest(m);mix=resolve(m,{'ppo':{**custom(),'algorithm':'grpo'}})
    assert mix['ppo_weight']>0 and mix['ppo_kl_coef']==0 and mix['ppo_reuse']==1
    assert actor_genesis_policy(SimpleNamespace(**mix,peer_local_objectives=True),m)==shared_policy(m)


def test_rl_only_room_can_add_sft_without_genesis_change():
    m=pt_room();m['training']=canonical_training({'enabled':True,'ppo_hf_repo':'example/rl','ppo_hf_revision':'b'*40,'sft_weight':0.})
    m=validate_manifest(m);mix=resolve(m,{'sft':sft_custom()})
    assert mix['sft_weight']>0
    assert actor_genesis_policy(SimpleNamespace(**mix,peer_local_objectives=True),m)==shared_policy(m)


def test_private_objectives_reach_trainer_without_new_policy(tmp_path,monkeypatch):
    c=WebviewController(tmp_path);m=pt_room();p=c._room_path(ROOM);atomic_json(p,m);before=p.read_bytes()
    data=c.save_peer_datasets({'room':ROOM,'pt_sources':[],'choices':{'sft':sft_custom(),'ppo':{**custom(),'algorithm':'grpo'}}})
    assert data['effective_mixed']['rl_algorithm']=='grpo' and data['room_mixed'] is None
    cmds=[];monkeypatch.setattr(c.train,'start',lambda cmd,log:cmds.append(cmd) or 42)
    launch={'room':ROOM,'ws':'ws://127.0.0.1:8080/ws','kind':'loha','rank':32,'use_peer_datasets':True,'mixed_training':{}}
    c.start(launch);cmd=cmds[-1]
    assert '--peer-local-objectives' in cmd and '--mix-policy' not in cmd
    assert cmd[cmd.index('--rl-algorithm')+1]=='grpo'
    assert cmd[cmd.index('--sft-hf-repo')+1]=='example/private-sft'
    assert not (p.parent/'mixed-objectives-v66.json').exists() and p.read_bytes()==before
    # Existing PT journal must not force a new room when enabling private objectives.
    c.profiles[ROOM].journal.write_bytes(b'committed history')
    c.start(launch);assert '--peer-local-objectives' in cmds[-1]
    c.save_peer_datasets({'room':ROOM,'pt_sources':[],'choices':{'sft':{'mode':'off'},'ppo':{'mode':'off'}}})
    c.start(launch);assert '--ppo-hf-repo' not in cmds[-1] and '--sft-hf-repo' not in cmds[-1]
    assert '--peer-local-objectives' in cmds[-1]


def test_browser_pt_only_room_can_choose_sft_and_grpo():
    from playwright.sync_api import sync_playwright
    d={'room':ROOM,'room_pt':[PT],'room_mixed':None,'choices':{},'pt_sources':[],'legacy_mixed':False,'effective_mixed':{'enabled':False},'task':'causal-lm'}
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
        page=browser.new_page(viewport={'width':520,'height':800});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.set_content(compose_html(),wait_until='domcontentloaded')
        page.evaluate('d=>{document.getElementById("room").value=d.room;peerDataState=d;peerSummary();navigate("training");}',d)
        page.locator('#peerDataOpen').click()
        for heading,role in [('SFT · 教師あり学習','sft'),('PPO / GRPO · 強化学習','ppo')]:
            card=page.locator('.peer-data-role').filter(has=page.get_by_role('heading',name=heading))
            card.get_by_label('使用するデータ').select_option('custom')
            card.get_by_label('データ形式').select_option('local')
            if role=='ppo':card.get_by_label('強化学習方式').select_option('grpo')
            card.get_by_label('JSONL ファイル').fill('/tmp/'+role+'.jsonl')
        choices=page.evaluate('peerDataRead().choices')
        assert choices['sft']['fields']['sft_jsonl']=='/tmp/sft.jsonl'
        assert choices['ppo']['algorithm']=='grpo' and choices['ppo']['fields']['ppo_jsonl']=='/tmp/ppo.jsonl'
        assert not errors,errors
        browser.close()


def test_switch_from_ppo_archives_only_local_snapshots(tmp_path):
    from patchlib.paired_checkpoint_v75 import snapshot_path as pair_path
    from patchlib.localprogress import snapshot_path as working_path
    j=SimpleNamespace(path=tmp_path/'journal.sqlite');j.path.write_bytes(b'signed history')
    pair_path(j).write_bytes(b'pair');working_path(j).write_bytes(b'working')
    archived=retire_local_pair(j)
    assert len(archived)==2 and {p.read_bytes() for p in archived}=={b'pair',b'working'}
    assert j.path.read_bytes()==b'signed history' and not pair_path(j).exists() and not working_path(j).exists()
    assert retire_local_pair(j)==[]
