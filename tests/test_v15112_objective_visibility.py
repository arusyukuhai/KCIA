from types import SimpleNamespace
import pytest
from patchlib.objective_metrics_v107 import objective_snapshot
from patchlib.live_telemetry import LocalTelemetry, history_samples
from patchlib.cli import run_step
from patchlib.mixed_learning_v65 import MixedObjectiveTrainer
from tests.test_mixed_learning_v65 import make_args, setup_model, write, ToyTokenizer
from patchlib.peer_datasets import resolve
from tests.test_v15111_private_objectives import pt_room
from test_v15064_grpo_chat import RLTokenizer

@pytest.mark.parametrize('algorithm',['ppo','grpo'])
def test_actual_private_objective_backward(tmp_path,algorithm):
    sft=write(tmp_path,'sft.jsonl',[{'prompt':'Hi','response':'there'}])
    rl=write(tmp_path,'rl.jsonl',[{'prompt':'Hi','reference':'yes'}])
    chosen=resolve(pt_room(),{'sft':{'mode':'custom','fields':{'sft_jsonl':str(sft)}},'ppo':{'mode':'custom','algorithm':algorithm,'fields':{'ppo_jsonl':str(rl)}}})
    args=make_args(tmp_path,**chosen)
    model,adapter,opt,batch=setup_model()
    trainer=MixedObjectiveTrainer(args,RLTokenizer());args._v65_mixer=trainer
    try:
        pending=objective_snapshot(args)
        assert pending['sft_configured']==1 and pending[algorithm+'_configured']==1
        assert pending['sft_batches']==0 and pending['sft_loss'] is None
        run_step(model,adapter,opt,batch,args)
        result=objective_snapshot(args)
        assert result['pt_batches']==result['sft_batches']==result[algorithm+'_batches']==1
        assert result['sft_loss'] is not None and result[algorithm+'_actor_loss'] is not None
        other='grpo' if algorithm=='ppo' else 'ppo'
        assert result[other+'_configured']==0 and result[other+'_actor_loss'] is None
        path=tmp_path/'metrics.jsonl';writer=LocalTelemetry(path,sample_seconds=0)
        writer.record(steps=1,loss=1.,emitted=0,inbound_applied=0,inbox=0,channels=0,objective_metrics=result)
        writer.close()
        row=history_samples(path,window_seconds=0,max_points=50)[0]
        assert row['sft_batches']==1 and row[algorithm+'_actor_loss']==result[algorithm+'_actor_loss']
    finally:trainer.close()

def test_pt_only_configuration_is_not_false_positive(tmp_path):
    args=make_args(tmp_path)
    model,adapter,opt,batch=setup_model();run_step(model,adapter,opt,batch,args)
    result=objective_snapshot(args)
    assert result['pt_batches']==1
    assert all(result[name+'_configured']==result[name+'_batches']==0 for name in ('sft','ppo','grpo'))

def test_private_linear_critic():
    from tests.test_v15065_peer_datasets import custom
    options=resolve(pt_room(),{'ppo':{**custom(),'algorithm':'ppo','critic':{'critic_kind':'linear','critic_lr':.002}}})
    assert options['critic_kind']=='linear' and options['critic_lr']==.002
    assert not options['distributed_critic']
    with pytest.raises(ValueError):resolve(pt_room(),{'ppo':{**custom(),'algorithm':'grpo','critic':{'critic_kind':'linear'}}})

def test_gui_without_objective_panel_and_graph():
    from playwright.sync_api import sync_playwright
    from patchlib.webview_gui import compose_html
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
        page=browser.new_page(viewport={'width':1000,'height':850}); errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.set_content(compose_html(),wait_until='domcontentloaded')
        page.evaluate('''()=>{run={running:true,pid:42,model_id:'test'};latestTelemetry=[{trainer_pid:42,steps:1,elapsed_s:1,state:'training',pt_configured:1,pt_batches:1,sft_configured:1,sft_batches:1,sft_loss:2.5,ppo_configured:0,grpo_configured:1,grpo_batches:1,grpo_actor_loss:0,grpo_flat_reward_streak:1}];drawRun();plot('monitorSftLossPlot','sft_loss');}''')
        assert page.locator('#objectiveLiveStatus').count()==0
        assert page.get_by_text('LOCAL OBJECTIVES',exact=False).count()==0
        assert page.locator('.training-left > .surface').count()==3
        assert page.locator('.training-left > .surface').evaluate_all("els=>els.map(e=>e.className)")==['surface metrics','surface charts','surface logpane']
        assert page.locator('#monitorSftLossPlot circle').count()>0
        assert page.evaluate("()=>chartPoints('grpo_actor_loss')[0].y")==0
        assert page.locator('#monitorPpoActorLossPlot').count()==1
        assert page.locator('#monitorGrpoActorLossPlot').count()==1
        page.evaluate('()=>{run.pid=43;drawRun()}')
        assert not errors,errors
        browser.close()

def test_private_critic_reaches_launcher(tmp_path,monkeypatch):
    from patchlib.webview_controller import WebviewController
    from patchlib.mix_gui_v66 import atomic_json
    from tests.test_v15065_peer_datasets import ROOM, custom
    c=WebviewController(tmp_path);path=c._room_path(ROOM);atomic_json(path,pt_room());original=path.read_bytes()
    data=c.save_peer_datasets({'room':ROOM,'pt_sources':[],'choices':{'ppo':{**custom(),'algorithm':'ppo','critic':{'critic_kind':'linear','critic_lr':.002}}}})
    assert data['effective_mixed']['critic_kind']=='linear'
    cmds=[];monkeypatch.setattr(c.train,'start',lambda cmd,log:cmds.append(cmd) or 42)
    result=c.start({'room':ROOM,'ws':'ws://127.0.0.1:8080/ws','kind':'loha','rank':32,'use_peer_datasets':True,'mixed_training':{}})
    assert cmds[-1][cmds[-1].index('--critic-kind')+1]=='linear'
    assert cmds[-1][cmds[-1].index('--critic-lr')+1]=='0.002'
    assert 'private-' in result['critic_dir'] and path.read_bytes()==original
