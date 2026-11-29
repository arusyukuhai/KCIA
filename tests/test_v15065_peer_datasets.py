import pytest
from patchlib.room_manifest import make_hf_manifest,manifest_digest,validate_manifest
from patchlib.room_training_v119 import canonical_training,shared_policy
from patchlib.peer_datasets import resolve,validate_pt
from patchlib.mix_gui_v66 import objective_policy,atomic_json
from patchlib.webview_controller import WebviewController
from patchlib.webview_gui import compose_html

PT={'repo':'example/pt','revision':'a'*40,'config':None,'split':'train','columns':{'text':'text'},'weight':1.}
ROOM='x'*32

def manifest(algorithm='grpo'):
    m=make_hf_manifest('example/model','main',[PT]);settings={'enabled':True,'sft_hf_repo':'example/sft','sft_hf_revision':'b'*40,'ppo_hf_repo':'example/rl','ppo_hf_revision':'c'*40}
    if algorithm=='grpo':settings.update(rl_algorithm='grpo',ppo_kl_coef=0.,ppo_reuse=1)
    m['training']=canonical_training(settings)
    return validate_manifest(m)

def custom(repo='example/private'):
    return {'mode':'custom','fields':{'ppo_hf_repo':repo,'ppo_hf_revision':'d'*40,'ppo_hf_split':'train','ppo_hf_prompt_column':'question','ppo_hf_reference_column':'answer'}}

@pytest.mark.parametrize('algorithm',['ppo','grpo'])
def test_private_rl_preserves_room_policy(tmp_path,algorithm):
    m=manifest(algorithm);digest=manifest_digest(m);policy=shared_policy(m)
    mixed=resolve(m,{'ppo':custom()});assert mixed['ppo_hf_repo']=='example/private';assert mixed['rl_algorithm']==algorithm
    assert mixed['sft_hf_repo']=='example/sft'
    pin=tmp_path/'pin.json';atomic_json(pin,policy);assert objective_policy(mixed,pinned=pin)==policy
    assert manifest_digest(m)==digest
    assert resolve(m,{'ppo':{'mode':'off'}})['ppo_hf_repo']==''
    assert objective_policy(resolve(m,{'ppo':{'mode':'off'},'sft':{'mode':'off'}}),pinned=pin)==policy

@pytest.mark.parametrize('bad',[{'ppo':{'mode':'custom','fields':{'ppo_hf_repo':'example/x'}}}, {'ppo':{'mode':'custom','fields':{'ppo_hf_repo':'example/x','ppo_hf_revision':'a'*40,'ppo_weight':99}}}, {'ppo':{'mode':'custom','fields':{}}}])
def test_invalid_private_choice_rejected(bad):
    with pytest.raises(ValueError):resolve(manifest(),bad)

def test_jsonl_and_reset(tmp_path):
    file=tmp_path/'private.jsonl';file.write_text('{"prompt":"q","reference":"a"}\n')
    m=manifest();x=resolve(m,{'ppo':{'mode':'custom','fields':{'ppo_jsonl':str(file)}}});assert x['ppo_jsonl']==str(file) and not x['ppo_hf_repo']
    assert resolve(m,{})['ppo_hf_repo']=='example/rl'
    assert validate_pt(m,[])==[]
    with pytest.raises(Exception):validate_pt(m,[{**PT,'columns':{'input':'x','target':'y'}}])

def test_controller_saved_preferences_isolated_from_manifest(tmp_path):
    c=WebviewController(tmp_path);m=manifest();path=c._room_path(ROOM);atomic_json(path,m)
    before=path.read_bytes();d=c.peer_dataset_settings({'room':ROOM});assert d['room_mixed']['ppo_hf_repo']=='example/rl'
    choice={'room':ROOM,'pt_sources':[{**PT,'repo':'example/newpt'}],'choices':{'ppo':custom()}}
    saved=c.save_peer_datasets(choice);assert saved['effective_mixed']['ppo_hf_repo']=='example/private';assert saved['room_mixed']['ppo_hf_repo']=='example/rl'
    assert path.read_bytes()==before
    assert c.peer_dataset_settings({'room':ROOM})['pt_sources'][0]['repo']=='example/newpt'
    second=WebviewController(tmp_path);assert second.peer_dataset_settings({'room':ROOM})['choices']['ppo']['mode']=='room'
    second.profiles[ROOM].close()
    c.profiles[ROOM].close();profile=c.profiles[ROOM].name
    # A reclaimed *same* profile retains the private choices; a different simultaneously active peer does not.
    # Give this peer durable history, matching the real resume selection policy.
    c.profiles[ROOM].journal.write_bytes(b'history')
    c=WebviewController(tmp_path);assert c.peer_dataset_settings({'room':ROOM})['choices']==choice['choices'];assert c.profiles[ROOM].name==profile
    c.save_peer_datasets({'room':ROOM,'pt_sources':[],'choices':{}})
    assert c.peer_dataset_settings({'room':ROOM})['pt_sources']==[]
    assert c.peer_dataset_settings({'room':ROOM})['effective_mixed']['ppo_hf_repo']=='example/rl'
    assert path.read_bytes()==before

def test_browser_edit_save_and_reset():
    from playwright.sync_api import sync_playwright
    d={'room':ROOM,'room_pt':[PT],'room_mixed':{'rl_algorithm':'grpo','ppo_hf_repo':'example/rl','ppo_hf_revision':'c'*40,'ppo_hf_split':'train','ppo_reward':'exact','sft_hf_repo':'example/sft','sft_hf_revision':'b'*40,'sft_hf_split':'train'},'choices':{},'pt_sources':[],'legacy_mixed':False,'effective_mixed':{}}
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
        for width in (1000,520):
            page=browser.new_page(viewport={'width':width,'height':800});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
            page.set_content(compose_html(),wait_until='domcontentloaded')
            page.evaluate('d=>{document.getElementById("room").value=d.room;peerDataState=d;peerSummary();navigate("training");}',d)
            page.locator('#peerDataOpen').click();assert page.locator('#peerDataDialog').is_visible()
            role=page.locator('.peer-data-role').filter(has=page.get_by_role('heading',name='GRPO · 強化学習'))
            role.locator('select').first.select_option('custom');role.locator('select').nth(1).select_option('local')
            role.get_by_label('JSONL ファイル').fill('/tmp/private.jsonl')
            assert page.evaluate('peerDataRead().choices.ppo.fields.ppo_jsonl')=='/tmp/private.jsonl'
            assert page.evaluate('peerDataState.room_mixed.ppo_hf_repo')=='example/rl'
            page.locator('#peerDataReset').click();assert page.evaluate('peerDataRead().choices.ppo.mode')=='room'
            page.locator('#peerDataClose').click();assert not page.locator('#peerDataDialog').is_visible();assert not errors,errors
            page.close()
        browser.close()

def test_saved_choices_reach_trainer_command(tmp_path,monkeypatch):
    c=WebviewController(tmp_path);m=manifest();atomic_json(c._room_path(ROOM),m)
    c.save_peer_datasets({'room':ROOM,'pt_sources':[{**PT,'repo':'example/privatept'}],'choices':{'ppo':custom()}})
    cmds=[];monkeypatch.setattr(c.train,'start',lambda cmd,log:cmds.append(cmd) or 42)
    c.start({'room':ROOM,'ws':'ws://127.0.0.1:8080/ws','kind':'loha','rank':32,'use_peer_datasets':True,'mixed_training':{}})
    cmd=cmds[-1]
    assert cmd[cmd.index('--ppo-hf-repo')+1]=='example/private'
    assert cmd[cmd.index('--rl-algorithm')+1]=='grpo'
    import json
    from pathlib import Path
    assert json.loads(Path(cmd[cmd.index('--peer-pt-sources-file')+1]).read_text())[0]['repo']=='example/privatept'
    c.save_peer_datasets({'room':ROOM,'pt_sources':[],'choices':{}})
    c.start({'room':ROOM,'ws':'ws://127.0.0.1:8080/ws','kind':'loha','rank':32,'use_peer_datasets':True,'mixed_training':{}})
    cmd=cmds[-1];assert cmd[cmd.index('--ppo-hf-repo')+1]=='example/rl';assert '--peer-pt-sources-file' not in cmd
    assert c.peer_pt_settings({'room':ROOM})['mode']=='room'
