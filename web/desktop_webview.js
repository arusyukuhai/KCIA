'use strict';
// KCIA: local WebView controller. Fixed Python RPC allowlist; no HTTP listener.
const $ = (id) => document.getElementById(id);
const translations = {
  ja: {
    workspace:'ワークスペース',system:'システム',checkpoints:'チェックポイント',weightFiles:'モデル重み',genesis:'初期重み',
    modelsSubtitle:'分散モデルを見つけて管理する',language:'言語',connecting:'接続中',
    modelCurrentLoss:'直近のLoss',modelCurrentAccuracy:'直近のTop-1',autoRankLabel:'ランク（自動・共通）',
    modelActivityLabel:'表示',modelActivityActive:'オンライン優先',modelActivityAll:'すべて',modelActivityFavorites:'お気に入り',
    modelsIntro:'モデルはアーキテクチャと既定データセットを含む学習空間です。',refreshModels:'一覧を更新',
    source:'表示',all:'すべて',local:'ローカル（デバッグ）',public:'WANルーム',searchModels:'モデル名・データセットで検索',
    noModels:'モデルがまだありません。「一覧を更新」を押してください。',independentExperiment:'同じ設定でも別の実験として作成する',selectedModel:'選択中のモデル',
    networkPeers:'オンライン人数',architecture:'アーキテクチャ',sizeEstimate:'規模の目安',revision:'リビジョン',
    defaultDatasets:'既定のデータセット',useModel:'このモデルを選択',goTraining:'学習画面へ',
    trainingIntro:'LoHa / LoRA · 継続FedSum · ローカル学習メトリクス',start:'▶ 開始 / 再開',
    pause:'Ⅱ 学習停止（中継継続）',disconnect:'ネットワークから切断',saveLog:'ログを保存',localLoss:'ローカルミニバッチ',
    accuracy:'トークン正解率',localAccuracy:'学習中のTop-1（検証ではない）',throughput:'学習速度',
    historyWindow:'表示期間',chartBoth:'全指標',ptAccuracyChart:'PT · 次トークンTop-1',sftAccuracyChart:'SFT · 応答Top-1',sftPreferenceChart:'SFT · 選好ペア勝率',ppoReferenceChart:'PPO · 正解文との位置一致率',ppoRewardChart:'PPO / GRPO · 平均報酬（精度ではない）',ppoKlChart:'PPO · 近似KL',ppoCriticLossChart:'PPO · Critic Loss',chartLossOnly:'Lossを拡大',chartAccuracyOnly:'Top-1を拡大',entireRun:'実行全期間',lossChart:'Lossの推移',accuracyChart:'Top-1正解率の推移',activity:'直近ログ',copy:'コピー',
    trainingSettings:'学習設定',adapter:'アダプター',optimizer:'最適化手法',learningRate:'学習率',
    publishPolicy:'送信間隔',wanPublish:'WAN · モデル規模＋更新サイズで自動調整',customPublish:'カスタム（手動）',adaptivePublish:'従来の自動調整（デバッグ）',stepsPerUpdate:'ミニバッチ/更新',snapshotPriority:'スナップショット同期中',continueTraining:'学習を継続（推奨）',pauseTraining:'学習を一時停止',turnTransport:'TURNトランスポート',relayPolicy:'ICE候補',anyIce:'自動選択（推奨）',relayOnly:'TURNのみ（診断用）',
    localSteps:'公開ごとのステップ',contextLength:'文脈長',peers:'参加者（観測値）',cacheFraction:'VRAMキャッシュ率',
    streaming:'重み読込',normal:'通常',streamMode:'ストリーミング',reinitEvery:'再初期化間隔',
    advanced:'詳細設定',wideRank:'Embedding rank',journalSize:'履歴上限 GiB',baseCheckpoint:'初期 .fstate（任意）',
    settingsNote:'設定は新規ワーカー起動時に適用。学習停止中も署名済み更新とモデル断片を中継します。',
    datasetsIntro:'公開データセットを検索し、新規モデルに複数追加できます。',search:'検索',
    searchHF:'Hugging Faceでデータセットを探す',searchToStart:'公開Hugging Face Hubを検索してください。',
    hubCatalog:'Hugging Face 公開カタログ',attachedDatasets:'モデルに追加するデータセット',datasetRepo:'リポジトリ',
    weight:'混合ウェイト',columnMap:'列マッピング（例 text=text）',addDataset:'＋ データセットを追加',
    evalIntro:'学習済み重みから実際に推論します。',trainedEval:'学習中のモデル（優先）／保存済み',savedEval:'保存済みCheckpointのみ',evalScope:'使用する重み',captureSnapshot:'現在の重みを保存',baseOnly:'初期重み（手動選択）',currentModel:'モデル',
    prompt:'プロンプト',precision:'精度 / 量子化',maxTokens:'生成最大トークン',generate:'▶ 推論',cancel:'中止',
    evalDisclaimer:'学習中の同一モデルなら追加の重み保存は不要。保存済み重みや量子化を明示的に使用する場合はディスク領域が必要です。',
    output:'出力',networkIntro:'この端末から現在確認できるWebRTC接続だけを可視化します。',
    connections:'現在の接続',localView:'この端末が接続したWANピア（全体図ではありません）',
    networkTelemetry:'ネットワーク統計',connectedPeers:'接続中ピア',duplicates:'重複イベント',
    appliedEvents:'適用した更新',inbox:'受信キュー',
    networkNote:'直接接続した隣接ピアのみ表示します。他ピア間の接続は観測できないため描きません。',
    newIntro:'アーキテクチャ、データセット集合、実行設定を固定して新規モデルを作成します。',
    newId:'新しいID',createModel:'モデルを作成',browseModels:'モデルを検索',identity:'モデルの識別情報',
    modelId:'Hugging FaceモデルID',modelRevision:'リビジョン（コミットSHA推奨）',
    creationMode:'作成方式',tokenizerModel:'使用するTokenizer',tokenizerRevision:'Tokenizerリビジョン',copyWeights:'既存モデルを重みごとコピー',copyArchitecture:'既存モデルの構造だけコピー',codeArchitecture:'Pythonで構造を設計（Transformers Config）',configInit:'構造から再初期化',initialization:'初期化',randomInit:'TinyStoriesランダム初期化',pretrained:'事前学習済み',task:'タスク',
    visibility:'公開範囲',private:'非公開',signaling:'シグナリング WebSocket',networkId:'ネットワーク識別子',
    pickDatasets:'データセットを探す',modelCode:'モデルアーキテクチャ・Python',notExecuted:'安全な構造解析',
    codeNote:'安全なbuild_config()を静的解析して参加ピアで再構成します。任意Python文の実行はできません。',
    loadCode:'.pyを開く',codeSource:'コード配布元URL（任意）',publishModel:'選択中モデルを公開登録',
    viewTraining:'学習を表示',download:'選択',notChecked:'未検証',cannotTrain:'学習不可',candidate:'要動作確認',
    needSelect:'モデルを選択してください',offline:'停止中',relay:'中継のみ',training:'学習中',
    stopping:'終了処理中',idle:'停止中',unknown:'判定できません',modelSaved:'モデル設定を保存しました',
    alreadyTraining:'学習は既に動作しています',trainStarted:'学習を開始しました',trainResumed:'学習を再開しました',
    trainPaused:'学習を停止しました。更新とモデルの中継は続いています。',
    disconnecting:'切断を要求しました。チェックポイント保存を待ってください。',
    noAccuracy:'タスクが非対応、または正解率の計測待ち',unknownModel:'対応可否は未確認です。',
    autoTraining:'WAN学習優先 · 自動資源調整',autoNote:'WAN既定では32ミニバッチごとに署名付き更新を公開。GPU/メモリ最適化は継続。',datasetDuplicate:'同じデータセットは既に追加されています',datasetAdded:'データセットを追加しました',datasetLimit:'一つのモデルにつき最大12件です',
    pleaseSearch:'データセットを検索してください',modelSelected:'モデル設定を読み込みました',
    hubError:'Hubへの接続に失敗しました',evalRunning:'推論プロセスでモデルを読み込んでいます',
    noBrowser:'Pythonブリッジがありません。python -m patchlib.cli gui で起動してください。',
    noNetwork:'学習ピアが接続されていません',lastSeen:'直近メトリクスから取得',checkNeeded:'環境依存・未検証',
    unsupported:'未対応',createFirst:'最初にモデルを作成してください',noDataset:'データセットを追加してください',
    localScope:'端末のみ・WAN未登録',remoteScope:'WAN公開 · kcia.tech',registeredWan:'WAN登録済み（確認履歴）',current:'選択中'
  },
  en: {
    workspace:'WORKSPACE',system:'SYSTEM',checkpoints:'Checkpoints',weightFiles:'Weights',genesis:'Genesis',
    modelsSubtitle:'Discover and manage distributed models',language:'Language',connecting:'Connecting',
    modelCurrentLoss:'LATEST LOSS',modelCurrentAccuracy:'LATEST TOP-1',autoRankLabel:'Rank · auto / shared',
    modelActivityLabel:'Show',modelActivityActive:'Online first',modelActivityAll:'All rooms',modelActivityFavorites:'Favorites',
    modelsIntro:'Each model includes architecture, default datasets, and a shared training space.',refreshModels:'Refresh models',
    source:'Source',all:'All',local:'Local (debug)',public:'WAN rooms',searchModels:'Search models or datasets',
    noModels:'No models yet. Refresh the directory to begin.',independentExperiment:'Create an independent experiment with identical settings',selectedModel:'SELECTED MODEL',
    networkPeers:'ONLINE PEERS',architecture:'ARCHITECTURE',sizeEstimate:'SIZE ESTIMATE',revision:'REVISION',
    defaultDatasets:'DEFAULT DATASETS',useModel:'Select this model',goTraining:'Open training',
    trainingIntro:'LoHa / LoRA · continual FedSum · local training metrics',start:'▶ Start / resume',
    pause:'Ⅱ Pause · keep relaying',disconnect:'Disconnect',saveLog:'Save log',localLoss:'Local minibatch',
    accuracy:'TOKEN ACCURACY',localAccuracy:'Local top-1, not validation',throughput:'Throughput',
    historyWindow:'DISPLAY RANGE',chartBoth:'All metrics',ptAccuracyChart:'PT · token Top-1',sftAccuracyChart:'SFT · response Top-1',sftPreferenceChart:'SFT · preference-pair win',ppoReferenceChart:'PPO · reference token match',ppoRewardChart:'PPO / GRPO · reward (not accuracy)',ppoKlChart:'PPO · approximate KL',ppoCriticLossChart:'PPO · Critic loss',chartLossOnly:'Enlarge loss',chartAccuracyOnly:'Enlarge Top-1',entireRun:'実行全期間',lossChart:'Loss history',accuracyChart:'Top-1 accuracy',activity:'RECENT ACTIVITY',copy:'Copy',
    trainingSettings:'TRAINING SETTINGS',adapter:'Adapter',optimizer:'Optimizer',learningRate:'Learning rate',
    publishPolicy:'Publication cadence',wanPublish:'WAN · model-size-aware automatic',customPublish:'Custom cadence',adaptivePublish:'Legacy adaptive (debug)',stepsPerUpdate:'Minibatches/update',snapshotPriority:'During snapshot sync',continueTraining:'Continue learning (recommended)',pauseTraining:'Pause learning',turnTransport:'TURN transport',relayPolicy:'ICE candidates',anyIce:'Automatic (recommended)',relayOnly:'TURN only (diagnostic)',
    localSteps:'Steps / publication',contextLength:'Context length',peers:'Online peers (observed)',cacheFraction:'VRAM cache fraction',
    streaming:'Weight loading',normal:'Normal',streamMode:'Streamed',reinitEvery:'Reinitialization interval',
    advanced:'Advanced options',wideRank:'Embedding rank',journalSize:'Journal limit GiB',baseCheckpoint:'Initial .fstate (optional)',
    settingsNote:'Settings apply on worker startup. Signed updates and snapshots keep relaying while training is paused.',
    datasetsIntro:'Search the public Hub and attach multiple datasets to a new model.',search:'Search',
    searchHF:'Search Hugging Face datasets',searchToStart:'Search the public Hugging Face Hub to begin.',
    hubCatalog:'Hugging Face catalog',attachedDatasets:'DATASETS ATTACHED TO DRAFT',datasetRepo:'Repository',
    weight:'Mix weight',columnMap:'Column mapping (e.g. text=text)',addDataset:'＋ Add dataset',
    evalIntro:'Generate from the live trained model or a saved checkpoint.',trainedEval:'LIVE MODEL / SAVED WEIGHTS',savedEval:'SAVED CHECKPOINT ONLY',evalScope:'WEIGHTS SOURCE',captureSnapshot:'Save current weights',baseOnly:'Original HF base (explicit)',currentModel:'CURRENT MODEL',
    prompt:'PROMPT',precision:'PRECISION / QUANTIZATION',maxTokens:'MAX NEW TOKENS',generate:'▶ Generate',cancel:'Cancel',
    evalDisclaimer:'Live inference needs no additional weight export. Saved checkpoints or quantized inference may require disk space.',
    output:'OUTPUT',networkIntro:'Visualize real WebRTC links observable from this local peer.',
    connections:'LIVE CONNECTIONS',localView:'WAN peers seen by this device (not global topology)',
    networkTelemetry:'NETWORK TELEMETRY',connectedPeers:'Connected peers',duplicates:'Duplicate events',
    appliedEvents:'Applied updates',inbox:'Inbound queue',
    networkNote:'Only directly observed links are drawn. The links between other peers are not observable.',
    newIntro:'Create a model with immutable architecture, dataset collection, and training config.',
    newId:'New ID',createModel:'Create model',browseModels:'Browse models',identity:'MODEL IDENTITY',
    modelId:'Hugging Face model ID',modelRevision:'Revision (commit SHA recommended)',
    creationMode:'CREATE FROM',tokenizerModel:'Tokenizer (HF repository)',tokenizerRevision:'Tokenizer revision',copyWeights:'Copy pretrained model and weights',copyArchitecture:'Copy architecture, initialize new weights',codeArchitecture:'Build architecture in Python (HF Config)',configInit:'Seeded configuration',initialization:'Initialization',randomInit:'Random TinyStories initialization',pretrained:'Pretrained',task:'Task',
    visibility:'Visibility',private:'Private',signaling:'Signaling WebSocket',networkId:'Network identifier',
    pickDatasets:'Choose datasets',modelCode:'MODEL ARCHITECTURE · PYTHON',notExecuted:'STATIC CONFIG',
    codeNote:'Statically parsed build_config() can reconstruct built-in Transformers configs on peers. Arbitrary Python cannot run.',
    loadCode:'Open .py',codeSource:'Pinned source URL (optional)',publishModel:'Publish selected model',
    viewTraining:'View training',download:'Select',notChecked:'Unverified',cannotTrain:'Unavailable',candidate:'Needs test',
    needSelect:'Select a model first',offline:'Offline',relay:'Relay only',training:'Training',
    stopping:'Shutting down',idle:'Idle',unknown:'Unknown',modelSaved:'Model manifest saved',
    alreadyTraining:'Training is already running',trainStarted:'Training started',trainResumed:'Training resumed',
    trainPaused:'Training paused. Gossip and snapshot relay continue.',
    disconnecting:'Disconnect requested. Wait for checkpoint completion.',
    noAccuracy:'Waiting for accuracy or task unsupported',unknownModel:'Compatibility is not confirmed.',
    autoTraining:'WAN TRAINING · RESOURCE TUNING',autoNote:'WAN default: one signed update per 32 minibatches; hardware tuning remains enabled.',datasetDuplicate:'This dataset is already attached',datasetAdded:'Dataset attached',datasetLimit:'A model supports up to 12 datasets',
    pleaseSearch:'Search for a dataset',modelSelected:'Model settings loaded',
    hubError:'Cannot reach Hugging Face Hub',evalRunning:'Inference worker is loading model weights',
    noBrowser:'Python bridge missing. Launch python -m patchlib.cli gui.',
    noNetwork:'No training peer is connected',lastSeen:'From latest telemetry',checkNeeded:'Device-dependent / unverified',
    unsupported:'Unsupported',createFirst:'Create a model to begin',noDataset:'Add a dataset first',
    localScope:'Local only · not WAN registered',remoteScope:'WAN public · kcia.tech',registeredWan:'WAN registered (cached receipt)',current:'Selected'
  }
};
let lang='ja';let currentTab='models';let sources=[];let codePath='';let models=[];
let selected=null;let activatedRoom=null;let selectedByUser=false;let startupPreferredRoom=null;let bootPromise=null;let modelPage=0;let datasetsPage=0;let hubResults=[];let run={running:false};
let capabilities={};let latestTelemetry=[];let chartTelemetry=[];let chartHistoryAxis="steps";let lastHistoryFetch=0;let historyPending=false;let historyVersion=0;let startup=false;let lastLog='';let autoPlan=null;let autoPlanRequest=0;
// Keep bounded per-model metadata across room-list refreshes; multiple rooms
// can pin the same HF revision. Without this, every redraw repeats expensive
// Hub requests and ties up pywebview RPC worker threads.
const compatibilityPending=new Set(),compatibilityCache=new Map();
let compatibilityActive=0;const compatibilityQueue=[];
const compatibilityKey=x=>String(x.model)+'\0'+String(x.revision||'main');
function cacheCompatibility(key,value){
 // A Hub timeout is transient; do not permanently mark a model "unknown".
 const transient=value?.reason==='Hub metadata not available';
 compatibilityCache.delete(key);
 compatibilityCache.set(key,{result:value,expires:Date.now()+(transient?30000:300000)});
 if(compatibilityCache.size>128)compatibilityCache.delete(compatibilityCache.keys().next().value);
}
function cachedCompatibility(key){
 const hit=compatibilityCache.get(key);
 if(!hit)return null;
 if(Date.now()>=hit.expires){compatibilityCache.delete(key);return null;}
 return hit.result;
}
const t=(key)=>translations[lang][key]||key;
const m=(x)=>Number.isFinite(Number(x))?Number(x):0;
const short=(s,n=18)=>String(s||'—').length>n?String(s).slice(0,n)+'…':String(s||'—');
function translate(){document.documentElement.lang=lang;document.querySelectorAll('[data-t]').forEach(n=>{n.textContent=t(n.dataset.t)});document.querySelectorAll('[data-ph]').forEach(n=>n.placeholder=t(n.dataset.ph));$('screenSubtitle').textContent=t(currentTab==='models'?'modelsSubtitle':currentTab==='training'?'trainingIntro':currentTab==='datasets'?'datasetsIntro':currentTab==='eval'?'evalIntro':currentTab==='network'?'networkIntro':'newIntro');drawModels();drawSources();drawHub();drawSelection();drawRun();drawGraph();}
let toastTimer=null;
function notify(msg,error=false){const node=$('feedback');node.textContent=String(msg);node.classList.toggle('error',error);node.classList.add('show');clearTimeout(toastTimer);toastTimer=setTimeout(()=>node.classList.remove('show'),6500);}
function navigate(id){currentTab=id;for(const b of document.querySelectorAll('[data-tab]')){const active=b.dataset.tab===id;b.classList.toggle('current',active);b.setAttribute('aria-selected',active?'true':'false');}for(const panel of document.querySelectorAll('.screen'))panel.classList.toggle('active',panel.id==='panel-'+id);if(id==='new' && activatedRoom===get('room'))void prepareNewDraft().catch(e=>notify(e.message,true));if(id==='models'&&window.__kciaBridgeReady)void refreshModels().catch(()=>{});if(id==='training'){ensureDeviceCapabilities();scheduleChartPaint(true);if(run.model_id)void refreshChartHistory().catch(()=>{});void safe('Auto tuning',refreshAutoPlan)();}if(id==='eval'){void loopEval();void updateCheckpoints().catch(()=>{});}if(id==='new'){ensureDeviceCapabilities();void safe('Auto tuning',refreshAutoPlan)();}if(id==='datasets'&&!hubResults.length)void searchDatasets().catch(e=>{setText('datasetCount','Hub unavailable');$('datasetInspectNote').textContent=String(e.message||e);});$('breadcrumb').textContent='KCIA / '+(id==='new'?'NEW MODEL':id.toUpperCase());$('screenSubtitle').textContent=t(id==='models'?'modelsSubtitle':id==='training'?'trainingIntro':id==='datasets'?'datasetsIntro':id==='eval'?'evalIntro':id==='network'?'networkIntro':'newIntro');}
document.querySelectorAll('[data-tab]').forEach(b=>b.addEventListener('click',()=>navigate(b.dataset.tab)));
$('language').addEventListener('change',()=>{lang=$('language').value;translate();});
function get(id){return String($(id).value||'').trim();}
const DEFAULT_WAN_WS='wss://signal.kcia.tech/ws';
// Network state is internal; the public GUI no longer offers local debug controls.
const routes=Object.freeze({defaults:'defaults',newRoom:'new_room',setNetwork:'configure_network',setTrainingPrefs:'configure_training',probeNetwork:'probe_network',save:'save_room',join:'join_room',register:'register_room',
  publicModels:'list_rooms',localModels:'local_models',select:'select_model',compat:'model_compatibility',
  mixedSettings:'mixed_settings',peerPtSettings:'peer_pt_settings',peerData:'peer_dataset_settings',savePeerData:'save_peer_datasets',pickMixFile:'pick_training_file',
  mixPinDataset:'pin_mixed_dataset',mixProbeDataset:'probe_mixed_dataset',hubDiscover:'discover_hub_assets',rewardSearch:'search_reward_models',rewardInspect:'inspect_reward_model',device:'device_capabilities',datasets:'search_datasets',inspect:'inspect_dataset',preflightDatasets:'preflight_datasets',preflightTrain:'preflight_training',plan:'recommend_training',code:'register_code',start:'start_training',switch:'switch_training',
  status:'training_status',history:'training_history',pause:'stop_training',resume:'resume_training',disconnect:'disconnect_training',
  updateCheck:'update_check',updateStatus:'update_status',resetPreview:'preview_full_reset',resetRequest:'request_full_reset',
  open:'open_storage',paths:'storage_paths',copy:'copy_logs',saveLog:'save_logs',eval:'evaluate',evalStatus:'eval_status',cancelEval:'cancel_eval',evalCheckpoints:'available_checkpoints',captureSnapshot:'request_eval_snapshot',snapshotStatus:'eval_snapshot_status'});
let bridgeWait;
function ready(){return !!window.pywebview?.api&&typeof window.pywebview.api.defaults==='function';}
async function waitBridge(){if(ready())return window.pywebview.api;if(bridgeWait)return bridgeWait;bridgeWait=new Promise((resolve,reject)=>{const started=Date.now();let timer=null;function check(){if(ready()){clearTimeout(timer);resolve(window.pywebview.api);return;}if(Date.now()-started>9000){reject(new Error(t('noBrowser')));return;}timer=setTimeout(check,110);}check();}).finally(()=>{bridgeWait=null;});return bridgeWait;}
// A JS timeout cannot cancel a native Python RPC. Keep the underlying
// polling request registered until it actually settles, not until timeout.
const pollingRoutes=new Set(['status','history','evalStatus','evalCheckpoints','snapshotStatus','publicModels','localModels']);
const pollingRPCs=new Map();
function invokeRPC(bridge,name,action,payload){
 if(!pollingRoutes.has(action))return Promise.resolve().then(()=>bridge[name](payload));
 const key=JSON.stringify(payload),previous=pollingRPCs.get(action);
 if(previous){
   if(previous.key===key)return previous.promise;
   return Promise.reject(Error('RPC busy: '+action));
 }
 const promise=Promise.resolve().then(()=>bridge[name](payload));
 const entry={key,promise};pollingRPCs.set(action,entry);
 const release=()=>{if(pollingRPCs.get(action)===entry)pollingRPCs.delete(action);};
 promise.then(release,release);
 return promise;
}
async function api(action,payload={}){const name=routes[action];if(!name)throw Error('Unknown RPC route');const bridge=await waitBridge();if(typeof bridge[name]!=='function')throw Error('Missing Python RPC: '+name);
  const ms=(action==='preflightTrain'||action==='preflightDatasets')?30000:(action==='publicModels')?7500:(action==='hubDiscover'||action==='datasets'||action==='inspect'||action==='preflightTrain'||action==='preflightDatasets'||action==='plan'||action==='join'||action==='select'||action==='rewardSearch'||action==='rewardInspect'||action==='mixPinDataset')?16500:(action==='eval'||action==='captureSnapshot'||action==='mixProbeDataset')?45000:action==='switch'?75000:action==='status'?4500:action==='evalStatus'?20000:10000;
  let timer;try{return await Promise.race([invokeRPC(bridge,name,action,payload),new Promise((_,reject)=>timer=setTimeout(()=>reject(Error('RPC timeout: '+action)),ms))]);}finally{clearTimeout(timer);}}
function safe(title,call){return async (...args)=>{try{return await call(...args);}catch(e){notify(title+': '+String(e.message||e),true);return null;}};}
// Compact update indicator: no new panel or grid row in TRAINING.
let updateLastReady='';
async function refreshUpdate(request=false,manual=false){
  const button=$('updateCheck');if(!button)return;
  try{
    const r=await api(request?'updateCheck':'updateStatus');
    const prefix='KCIA / v'+r.current;
    const suffix={checking:' · …',ready:' · UPDATE READY',installer_required:' · INSTALLER REQUIRED',error:' · UPDATE ERROR',unconfigured:' · WAN',current:' · WAN',idle:' · WAN'}[r.state]||'';
    button.textContent=prefix+suffix;
    button.title=r.state==='ready'?'v'+r.version+' — '+(lang==='ja'?'次回起動時に適用':'applies at next launch'):r.state==='unconfigured'?(lang==='ja'?'更新配信元・公開鍵が未設定（または無効）':'Update channel not configured or disabled'):r.message||'更新確認 / Check for updates';
    if(r.state==='ready'&&r.version!==updateLastReady){updateLastReady=r.version;notify(lang==='ja'?'更新 v'+r.version+' を取得しました。次回起動時に適用します。':'Update v'+r.version+' ready for next launch.');}
    else if(r.state==='installer_required'&&('installer:'+r.version)!==updateLastReady){updateLastReady='installer:'+r.version;notify(lang==='ja'?'更新 v'+r.version+' は新しいランタイムが必要です。公式リリースから再インストールしてください。':'Update v'+r.version+' requires a new runtime. Reinstall from the official release page.');}
    else if(manual&&r.state==='checking')notify(lang==='ja'?'更新を確認中…':'Checking for updates…');
  }catch(e){if(manual)notify('Update: '+String(e.message||e),true);}
}
$('updateCheck')?.addEventListener('click',()=>void refreshUpdate(true,true));
function create(tag,cls,text){const el=document.createElement(tag);if(cls)el.className=cls;if(text!==undefined)el.textContent=String(text);return el;}
// Status polling must not invalidate the whole DOM every 900ms if nothing
// actually changed. This matters on the embedded Cocoa WebKit renderer.
function setText(id,text){const node=$(id),value=String(text);if(node.textContent!==value)node.textContent=value;}
function taglist(container,arr){container.replaceChildren();if(!arr||!arr.length){container.append(create('span','muted','—'));return;}for(const v of arr.slice(0,12))container.append(create('span','tag',v));}
function setPageControls(prefix,page,pages,count){setText(prefix+'Page',(page+1)+' / '+pages);$(prefix+'Prev').disabled=page<=0;$(prefix+'Next').disabled=page>=pages-1;if(prefix==='model')setText('modelCount',count+' models');}
function modelKey(x){return x.room_id;}
// Directory metrics come from the signaling server's persistent counters.
// Zero is a valid new-room value; missing legacy metrics are treated as zero.
const roomMetric=(x,key)=>{const v=Number(x?.[key]);return Number.isFinite(v)&&v>=0?v:0;};
const popularityScore=x=>4*Math.log1p(roomMetric(x,'cumulative_participants'))
  +2*Math.log1p(roomMetric(x,'training_seconds')/3600)
  +2*roomMetric(x,'online');
const compareDesc=(a,b,key)=>roomMetric(b,key)-roomMetric(a,key);
function modelSorted(items){
 const mode=get('modelSort')||'popular';
 return [...items].sort((a,b)=>{
   let diff=0;
   if(mode==='participants')diff=compareDesc(a,b,'cumulative_participants');
   else if(mode==='training')diff=compareDesc(a,b,'training_seconds');
   else if(mode==='online')diff=compareDesc(a,b,'online');
   else if(mode==='newest')diff=compareDesc(a,b,'created_at');
   else if(mode==='oldest'){
     // Unknown dates last, not before known legitimate creation times.
     const av=roomMetric(a,'created_at'),bv=roomMetric(b,'created_at');
     diff=(av===0)-(bv===0)||(av&&bv?av-bv:0);
   }else if(mode==='name')diff=String(a.model||'').localeCompare(String(b.model||''),'ja');
   else if(mode==='datasets')diff=(b.datasets?.length||0)-(a.datasets?.length||0);
   else diff=popularityScore(b)-popularityScore(a);
   return diff||compareDesc(a,b,'online')||compareDesc(a,b,'created_at')||
     String(a.room_id).localeCompare(String(b.room_id));
 });
}
// Favorite IDs are scoped to the signaling server and never uploaded.
let favoriteServer='',favoriteIds=new Set();
function favoriteRooms(){
 const url=get('ws');
 if(url!==favoriteServer){favoriteServer=url;favoriteIds=new Set();try{
   const saved=JSON.parse(window.localStorage?.getItem('kcia.models.favorites.v1:'+url)||'[]');
   if(Array.isArray(saved))favoriteIds=new Set(saved.filter(x=>typeof x==='string'&&/^[A-Za-z0-9_-]{24,64}$/.test(x)).slice(0,250));
 }catch(_){} }
 return favoriteIds;
}
function favoriteRoom(x){return !!x&&favoriteRooms().has(x.room_id);}
function modelPinned(x){return !!x&&(x.local||favoriteRoom(x)||x.room_id===startupPreferredRoom||x.room_id===activatedRoom||x.room_id===run.model_id||(selectedByUser&&x.room_id===selected?.room_id));}
function modelScoped(x){const scope=get('modelScope');return scope==='all'||(scope==='local'?(x.local&&!x.on_wan&&!x.wan_registered):(get('networkMode')==='internet'&&(x.on_wan||x.wan_registered)));}
function modelFiltered(){
 const q=get('modelFilter').toLowerCase(),activity=get('modelActivity');
 const list=modelSorted(models.filter(x=>modelScoped(x)&&
   (activity==='all'||(activity==='favorites'?favoriteRoom(x):roomMetric(x,'online')>0||modelPinned(x)))&&
   [x.model,...(x.datasets||[]),x.room_id].join(' ').toLowerCase().includes(q)));
 if(activity==='active'&&get('modelSort')==='popular')list.sort((a,b)=>Number(roomMetric(b,'online')>0)-Number(roomMetric(a,'online')>0));
 return list;
}
function modelOnlineText(x){return directoryStale&&(x.on_wan||x.wan_registered)?'~'+m(x.online):m(x.online);}
function modelEmptyText(){
 if(get('modelActivity')==='favorites')return lang==='ja'?'お気に入りのモデルがありません。モデルを選択して☆を押してください。':'No favorites. Select a room and press the star.';
 if(get('modelFilter'))return lang==='ja'?'検索条件に一致するモデルがありません。':'No matching models.';
 if(directoryStale)return lang==='ja'?'一覧を取得できません。接続を確認して再更新してください。':'Directory unavailable. Check connection and refresh.';
 if(get('modelActivity')!=='all'&&models.some(modelScoped))return lang==='ja'?'オンラインのモデルがありません。「すべて」で休止中のモデルも表示できます。':'No online models. Choose All rooms to view inactive rooms.';
 return lang==='ja'?'モデルがありません。NEW MODELから作成できます。':'No models. Create one from NEW MODEL.';
}
function renderDirectoryStatus(){
 const node=$('modelDirectoryStatus');if(!node)return;
 const online=models.filter(x=>modelScoped(x)&&roomMetric(x,'online')>0).length;
 const total=models.filter(modelScoped).length;
 const count=lang==='ja'?`${online} オンライン / ${total} モデル`:`${online} online / ${total} rooms`;
 const status=directoryStale?(lang==='ja'?' · 更新失敗（前回の値）':' · Refresh failed (last known)'):directoryUpdated?(lang==='ja'?' · '+new Date(directoryUpdated).toLocaleTimeString()+' 更新':' · Updated '+new Date(directoryUpdated).toLocaleTimeString()):'';
 node.textContent=count+status;
}
function updateFavoriteButton(){const button=$('favoriteModel');if(!button)return;const yes=favoriteRoom(selected);button.disabled=!selected||(!yes&&favoriteRooms().size>=250);button.textContent=yes?(lang==='ja'?'★ 登録済み':'★ Saved'):(lang==='ja'?'☆ お気に入り':'☆ Favorite');button.setAttribute('aria-pressed',String(yes));}
function formatTrainingHours(seconds){const hours=roomMetric({value:seconds},'value')/3600;
 return hours>=100?Math.floor(hours)+'h':hours>=1?hours.toFixed(1)+'h':Math.floor(hours*60)+'min';}
function statusClass(x){return x==='unavailable'||x==='unsupported'?'red':x==='candidate'||x==='unknown'?'amber':'gray';}
function compatName(comp){if(!comp)return t('notChecked');return comp.status==='unavailable'||comp.status==='unsupported'?t('cannotTrain'):comp.status==='candidate'?t('candidate'):t('unknown');}
function drawModels(){const list=modelFiltered();const pages=Math.max(1,Math.ceil(list.length/4));modelPage=Math.min(modelPage,pages-1);const root=$('modelCards'),scroll=root.scrollTop,focus=document.activeElement?.dataset?.roomId;root.replaceChildren();if(!list.length){root.append(create('div','empty',modelEmptyText()));}for(const item of list.slice(modelPage*4,(modelPage+1)*4)){
    const card=create('button','model-card'+(selected&&selected.room_id===item.room_id?' picked':''));card.type='button';card.dataset.roomId=item.room_id;const head=create('div','model-card-head');head.append(create('strong','',(favoriteRoom(item)?'★ ':'')+short(item.model.split('/').pop(),28)));
    const comp=item.compatibility;head.append(create('span','pill '+statusClass(comp?.status),compatName(comp)));card.append(head);
    card.append(create('div','mono muted truncate',item.model));
    const related=models.filter(x=>x.model===item.model&&x.revision===item.revision).length;
    const idText='ID '+String(item.room_id).slice(0,12)+' · '+(item.on_wan?t('remoteScope'):(item.wan_registered?t('registeredWan'):t('localScope')))+' · '+modelOnlineText(item)+' '+t('networkPeers')+(related>1?' · '+related+' distinct IDs':'');
    const idNode=create('small','',idText);idNode.title=String(item.room_id);card.append(idNode);
    if(item.on_wan||item.wan_registered){
      const hasStats=Number.isFinite(Number(item.cumulative_participants)) &&
        item.cumulative_participants!=null && Number.isFinite(Number(item.training_seconds)) &&
        item.training_seconds!=null;
      card.append(create('small','muted',hasStats
        ? '累計参加 '+Math.trunc(roomMetric(item,'cumulative_participants')).toLocaleString()+' ピア · '+
          '累計学習 '+formatTrainingHours(item.training_seconds)+' · ピア報告値'
        : '累計統計は未取得（シグナリングサーバーの更新が必要）'));
    }
    const tags=create('div','tag-list');taglist(tags,item.datasets);card.append(tags);card.addEventListener('click',()=>{selected=item;selectedByUser=true;historyVersion++;historyModel=item.room_id;chartTelemetry=[];chartHistoryAxis='steps';lastHistoryFetch=0;drawModels();drawSelection();scheduleChartPaint(true);if(currentTab==='training')void refreshChartHistory(true).catch(()=>{});queueCompatibility(item);});root.append(card);
  }if(focus){for(const card of root.children)if(card.dataset?.roomId===focus){card.focus({preventScroll:true});break;}}root.scrollTop=scroll;setPageControls('model',modelPage,pages,list.length);setText('modelsCounter',list.length);renderDirectoryStatus();
  // Probe only the visible page, without blocking rendering or flooding the Hub.
  if(ready())for(const item of list.slice(modelPage*4,(modelPage+1)*4))queueCompatibility(item);}
function inviteUrl(ws,room){
  if(!room||!/^[A-Za-z0-9_-]{24,64}$/.test(room))return '';
  const u=new URL('kcia://join');
  u.searchParams.set('ws',ws);u.searchParams.set('room',room);
  return u.toString();
}
function drawSelection(){const x=selected;updateFavoriteButton();
  $('inviteLink').value=x?inviteUrl(get('ws'),x.room_id):'';setText('selectedModelTitle',x?x.model.split('/').pop(): '—');setText('selectedModelId',x?x.model:'—');setText('modelPeerCount',x?modelOnlineText(x):'—');setText('modelCumulativePeers',x&&x.cumulative_participants!=null&&Number.isFinite(Number(x.cumulative_participants))?Math.trunc(roomMetric(x,'cumulative_participants')).toLocaleString()+' ピア':'未取得');setText('modelCumulativeTraining',x&&x.training_seconds!=null&&Number.isFinite(Number(x.training_seconds))?formatTrainingHours(x.training_seconds):'未取得');setText('modelTask',x?.task||'causal-lm');setText('modelRevision',x?short(x.revision||'—',15):'—');setText('modelSize',x?.compatibility?.parameters?formatParams(x.compatibility.parameters):'—');taglist($('modelDatasets'),x?.datasets||[]);
  drawSelectionMetrics();
  const cap=x?.compatibility;const badge=$('modelCompatibility');badge.textContent=compatName(cap);badge.className='pill '+statusClass(cap?.status);setText('compatibilityReason',cap?.reason||t('unknownModel'));$('selectModel').disabled=!x||cap?.status==='unsupported'||cap?.status==='unavailable';$('modelTrain').disabled=!x||cap?.status==='unsupported'||cap?.status==='unavailable';}
function drawSelectionMetrics(){const x=selected;
  // Telemetry belongs to the active room, never to an arbitrary selected card.
  const sample=x?.room_id===run.model_id?latestTelemetry.at(-1):null;
  const lastLoss=sample?.loss,lastAccuracy=sample?.accuracy;
  setText('modelCurrentLoss',lastLoss!=null&&Number.isFinite(Number(lastLoss))?Number(lastLoss).toFixed(4):'—');
  setText('modelCurrentAccuracy',lastAccuracy!=null&&Number.isFinite(Number(lastAccuracy))?(100*Number(lastAccuracy)).toFixed(2)+'%':'—');
}
function formatParams(v){return v>=1e9?(v/1e9).toFixed(1)+'B':v>=1e6?(v/1e6).toFixed(0)+'M':String(v);}
function queueCompatibility(item){
 if(!item||item.compatibility)return;
 const key=compatibilityKey(item),cached=cachedCompatibility(key);
 if(cached){item.compatibility=cached;return;}
 if(compatibilityPending.has(key))return;
 compatibilityPending.add(key);compatibilityQueue.push({model:item.model,revision:item.revision||'main',key});
 drainCompatibility();
}
function drainCompatibility(){
 while(compatibilityActive<2&&compatibilityQueue.length){
   const job=compatibilityQueue.shift();compatibilityActive++;
   void (async()=>{
     const result=await api('compat',{model:job.model,revision:job.revision}).catch(()=>({status:'unknown',reason:'Hub metadata not available',parameters:null}));
     cacheCompatibility(job.key,result);
     let changed=false;
     for(const item of models){
       if(compatibilityKey(item)===job.key){item.compatibility=result;changed=true;}
     }
     if(changed){drawModels();if(selected&&compatibilityKey(selected)===job.key)drawSelection();}
   })().finally(()=>{compatibilityActive--;compatibilityPending.delete(job.key);drainCompatibility();});
 }
}
let peerPtSources=[];
let directoryWs=null,directoryEpoch=0,directoryStale=false,directoryUpdated=0;
let cachedLocalRooms=[], cachedPublicRooms=[];
let directoryRemoteTask=null,directoryLocalTask=null,directoryLocalUpdated=0,directoryLocalAgain=false;
function updateModelDirectory(localAuthoritative=false){
 const map=new Map();
 for(const x of cachedPublicRooms)map.set(x.room_id,{...x,local:false,on_wan:true,wan_registered:true});
 for(const x of cachedLocalRooms){const prev=map.get(x.room_id);map.set(x.room_id,{...prev,...x,cumulative_participants:prev?.cumulative_participants??x.cumulative_participants,training_seconds:prev?.training_seconds??x.training_seconds,online:prev?.online??0,on_wan:!!prev?.on_wan,wan_registered:!!prev?.on_wan||!!x.wan_registered,local:true});}
 // Retain both bounded server (250) and local (201) lists: do not evict saved
 // rooms, favorites or the current room simply because popularity changed.
 models=modelSorted(Array.from(map.values()));
 for(const item of models){const hit=cachedCompatibility(compatibilityKey(item));if(hit)item.compatibility=hit;}
 if(selected){const fresh=models.find(x=>modelKey(x)===modelKey(selected));if(fresh)selected=fresh;else if(!selected.local||(localAuthoritative&&selected.room_id!==activatedRoom&&selected.room_id!==run.model_id))selected=null;}
 if(!selectedByUser&&startupPreferredRoom){const remembered=models.find(x=>x.room_id===startupPreferredRoom&&x.local);if(remembered)selected=remembered;}
 // Do not let background rankings replace a selected/activated room. If the
 // initial automatic choice is filtered out, select only a visible room.
 const visible=modelFiltered();
 if(!selected&&!selectedByUser)selected=visible[0]||null;
 else if(selected&&!selectedByUser&&!activatedRoom&&!startupPreferredRoom&&!visible.some(x=>x.room_id===selected.room_id))selected=visible[0]||null;
 drawModels();drawSelection();if(selected)queueCompatibility(selected);
}
async function refreshModels(options={}){
 const automatic=options.automatic===true,url=get('ws');
 if(directoryWs!==url){
   directoryWs=url;directoryEpoch++;cachedPublicRooms=[];cachedLocalRooms=[];
   directoryRemoteTask=null;directoryLocalTask=null;directoryLocalAgain=false;directoryLocalUpdated=0;directoryUpdated=0;directoryStale=false;
   selected=null;selectedByUser=false;updateModelDirectory();
 }
 const epoch=directoryEpoch,valid=()=>epoch===directoryEpoch&&get('ws')===url;
 if(!directoryRemoteTask){
   const task=api('publicModels',{ws:url}).then(remote=>{
     if(!valid())return;
     if(!Array.isArray(remote?.rooms))throw Error('Invalid WAN directory response');
     cachedPublicRooms=remote.rooms.slice(0,250);directoryStale=false;directoryUpdated=Date.now();updateModelDirectory();
   }).catch(e=>{if(valid()){directoryStale=true;updateModelDirectory();console.warn('KCIA WAN directory unavailable',e);}}).finally(()=>{if(directoryRemoteTask===task)directoryRemoteTask=null;});
   directoryRemoteTask=task;
 }
 // Local metadata scans are not required every 15 seconds. Explicit refreshes
 // after save/join always get a fresh scan, even if an earlier one is pending.
 if(automatic&&directoryLocalUpdated&&Date.now()-directoryLocalUpdated<60000)return;
 if(directoryLocalTask){if(!automatic)directoryLocalAgain=true;return directoryLocalTask;}
 const task=(async()=>{
   do{
     directoryLocalAgain=false;
     try{const local=await api('localModels',{ws:url});if(!valid())return;if(!Array.isArray(local?.models))throw Error('Invalid local directory response');cachedLocalRooms=local.models.slice(0,250);directoryLocalUpdated=Date.now();updateModelDirectory(true);}
     catch(e){if(valid())console.warn('KCIA local directory unavailable',e);}
   }while(valid()&&directoryLocalAgain);
 })().finally(()=>{if(directoryLocalTask===task)directoryLocalTask=null;});
 directoryLocalTask=task;
 return task;
}
$('refreshModels').addEventListener('click',safe('MODELS',async()=>{await refreshModels();await directoryRemoteTask;}));
$('modelFilter').addEventListener('input',()=>{modelPage=0;drawModels();});
$('modelScope').addEventListener('change',()=>{modelPage=0;updateModelDirectory();});
$('modelActivity').addEventListener('change',()=>{modelPage=0;updateModelDirectory();});
$('favoriteModel').addEventListener('click',()=>{
 if(!selected)return;const ids=favoriteRooms(),room=selected.room_id;
 if(!/^[A-Za-z0-9_-]{24,64}$/.test(room))return;
 if(ids.has(room))ids.delete(room);else if(ids.size<250)ids.add(room);
 try{window.localStorage?.setItem('kcia.models.favorites.v1:'+favoriteServer,JSON.stringify([...ids]));}catch(_){}
 drawModels();drawSelection();
});
// Persist only the local UI preference. Public ranking data always comes from WAN.
try { const saved=window.localStorage?.getItem('kcia.models.sort.v1');
  if(['popular','participants','training','online','newest','oldest','name','datasets'].includes(saved))$('modelSort').value=saved;
} catch(_) { /* WebView private mode may disable storage. */ }
$('modelSort').addEventListener('change',()=>{
  modelPage=0; models=modelSorted(models);drawModels();
  try{window.localStorage?.setItem('kcia.models.sort.v1',get('modelSort'));}catch(_){}
});
$('modelPrev').addEventListener('click',()=>{modelPage=Math.max(0,modelPage-1);drawModels();});$('modelNext').addEventListener('click',()=>{modelPage++;drawModels();});
function applyManifest(info,room){const v=info.manifest;if(!v?.model||!Array.isArray(v.datasets?.sources))throw Error('Invalid manifest');$('room').value=room;$('model').value=v.model.id;$('revision').value=v.model.revision;lastModelForRevision=v.model.id;$('task').value=v.model.architecture;if(v.adapter?.kind)$('kind').value=v.adapter.kind;$('adapterScope').value=v.adapter?.target_scope||'auto';$('creationMode').value=v.design?.mode==='code'?'code':v.design?.mode==='architecture'?'architecture':'weights';$('modelInitialization').value=v.design?'config':v.model.description==='kcia:random-tinystories-1m:v1'?'random':'pretrained';$('base').value='';syncCreationMode(false);$('seed').value=v.datasets.seed;$('codeUrl').value=v.code?.source||'';$('tokenizerModel').value=v.design?.tokenizer?.id||v.model.id;$('tokenizerRevision').value=v.design?.tokenizer?.revision||v.model.revision;sources=v.datasets.sources.map(s=>({...s,columns:{...s.columns}}));codePath='';$('codeEditor').value='';setText('codeStatus',v.code?.sha256?'SHA-256 '+v.code.sha256:'—');setText('fingerprint','SHA-256 '+info.sha256);drawSources();void refreshAutoPlan();}
async function selectModel(){
  const entry=selected;
  if(!entry)throw Error(t('needSelect'));
  const room=entry.room_id;
  // A WAN directory refresh can change object identity. Compare room IDs,
  // and reject if the user switches to a different card during an async RPC.
  activatedRoom=null;
  const result=await api('select',{room,ws:get('ws')});
  if(selected?.room_id!==room)throw Error('Model selection changed while loading; retry selection');
  applyManifest(result,room);
  $('visibility').value=(entry.on_wan||entry.registered_public||entry.wan_registered)?'public':'private';
  peerDataState=null;peerSummary();
  if(result.local===false){
    // Selecting a PUBLIC model is an explicit JOIN of that existing room ID,
    // not authorization to mint a new room. Persist the server-pinned manifest.
    const saved=await api('save',{...settingsPayload(true),prevent_duplicate:false});
    if(saved.sha256!==result.sha256)throw Error('Imported model fingerprint changed; refusing to join');
    await refreshModels();
  }
  if(selected?.room_id!==room)throw Error('Model selection changed while loading; retry selection');
  await reloadMixed(room);await loadPeerData(room);
  if(selected?.room_id!==room)throw Error('Model selection changed while loading; retry selection');
  activatedRoom=room;
  // A selection changes the GRAPH target, not the still-running worker.
  // Invalidate any old history request before it can paint over this room.
  historyVersion++;historyModel=room;chartTelemetry=[];chartHistoryAxis='steps';lastHistoryFetch=0;
  scheduleChartPaint(true);
  if(currentTab==='training')void refreshChartHistory(true).catch(()=>{});
  setText('evalModel',entry.model);
  if(!['causal-lm','seq2seq-lm'].includes(get('task')))$('evalMode').value='completion';
  renderEvalChat();
  notify(run.running&&run.model_id!==room
    ? 'モデルを選択しました。Startを押すと前の学習を正常停止して切り替えます。'
    : t('modelSelected'));
}
$('copyInvite').addEventListener('click',safe('Copy invite',async()=>{
  const link=$('inviteLink').value;
  if(!link)throw Error('Select a model first');
  $('inviteLink').focus();$('inviteLink').select();
  if(navigator.clipboard?.writeText){
    await navigator.clipboard.writeText(link);
    notify('参加リンクをコピーしました');
  }else notify('リンク欄を選択しました。手動でコピーできます');
}));
$('joinByInvite').addEventListener('click',safe('Join invitation',async()=>{
  const raw=get('joinInvite');const url=new URL(raw);
  if(url.protocol!=='kcia:'||url.hostname!=='join'||url.pathname!=='')throw Error('Invalid KCIA invitation');
  const ws=url.searchParams.get('ws'),room=url.searchParams.get('room');
  if(!ws||!room||!/^[A-Za-z0-9_-]{24,64}$/.test(room))throw Error('Invalid invitation');
  const existing=get('ws');
  if(run.running)throw Error('Disconnect the current training worker before changing networks');
  const loaded=await api('join',{room,ws});
  await api('setNetwork',{ws});
  $('ws').value=ws;$('networkMode').value=ws.startsWith('wss://')?'internet':'local';
  applyManifest(loaded,room);
  const saved=await api('save',{...settingsPayload(true),prevent_duplicate:false});
  if(saved.sha256!==loaded.sha256)throw Error('Invitation descriptor fingerprint changed');
  activatedRoom=room;await reloadMixed(room);await loadPeerData(room);await refreshModels().catch(()=>{});
  selected=models.find(x=>x.room_id===room)||{room_id:room,model:loaded.manifest.model.id,revision:loaded.manifest.model.revision,datasets:loaded.manifest.datasets.sources.map(x=>x.repo),local:true,online:0};
  selectedByUser=true;if(!modelScoped(selected))$('modelScope').value='all';if(get('modelActivity')==='favorites'&&!favoriteRoom(selected))$('modelActivity').value='active';drawModels();drawSelection();notify('参加リンクからモデルを読み込みました');
}));
$('selectModel').addEventListener('click',safe('Select model',selectModel));$('modelTrain').addEventListener('click',safe('Select model',async()=>{await selectModel();navigate('training');}));
function sourcePayload(){return sources.map(s=>({...s,columns:{...s.columns}}));}
// New pretrained repository: do not inherit TinyStories' random genesis.
// This also enables the low-RAM streaming loader for newly selected HF models.
// Existing pinned rooms are set by applyManifest() and are never rewritten.
let lastModelForRevision='';
$('model').addEventListener('change',()=>{
  if(lastModelForRevision&&lastModelForRevision!==get('model'))$('revision').value='main';
  lastModelForRevision=get('model');
  if(get('creationMode')==='weights' && get('model')!=='roneneldan/TinyStories-1M'
      && get('modelInitialization')==='random'){
    $('modelInitialization').value='pretrained';
    $('trainStreamingBase').value='on';
  }
});
function settingsPayload(imported=false){return {room:get('room'),model:get('model'),revision:get('revision'),task:get('task'),ws:get('ws'),seed:Number(get('seed')),initialization:get('modelInitialization'),creation_mode:get('creationMode'),sources:sourcePayload(),code_path:codePath,code_url:get('codeUrl'),tokenizer_model:get('tokenizerModel'),tokenizer_revision:get('tokenizerRevision'),adapter_kind:get('kind'),adapter_scope:get('adapterScope'),reinit_every:Number(get('trainReinitEvery')),mixed_training:imported?{enabled:false}:(peerDataState?.room===get('room')&&peerDataState.room_mixed?peerDataState.room_mixed:mixedPayload())};}
async function registerSavedModel(room, ws, roomPublic){
 try{
   const reg=await api('register',{room,ws,room_public:roomPublic});
   notify(reg.public?'WAN公開ディレクトリへ登録しました':'WAN非公開ルームとして登録しました');
   await refreshModels();
   return reg;
 }catch(e){
   notify('モデルはローカルに保存済みですが、サーバー登録は未完了: '+String(e.message||e),true);
   return null;
 }
}
async function saveModel(){
 // Repeated Create clicks must not silently mint another room ID. A new
 // experiment is an explicit NEW MODEL action, never a side effect of Save.
 if(activatedRoom&&activatedRoom===get('room'))
   throw Error('このモデルは保存済みです。再開はMODELSから行ってください。新規実験はNEW MODELを開いて明示的に作成してください。');
 if(!get('room'))await prepareNewDraft();
 if(!get('model'))throw Error('Hugging Faceモデルを指定するか「モデルを検索」から選択してください');
  if(!sources.length)throw Error('PTデータセットを1件以上追加してください（ルームマニフェストは現在1〜12件のPTソースが必須です）。');
  for(const source of sources)validateDatasetSpec(source);
  // Catch incomplete optional objectives before registering code or writing a manifest.
  mixedPayload();
 const code=get('creationMode')==='code'?$('codeEditor').value:'';
 if(code.trim()){
   const bytes=new TextEncoder().encode(code);
   if(bytes.length>256*1024)throw Error('Code is over 256KiB');
   let bin='';for(let i=0;i<bytes.length;i+=4096)bin+=String.fromCharCode(...bytes.slice(i,i+4096));
   const result=await api('code',{name:'architecture.py',contents:btoa(bin)});
   codePath=result.path;setText('codeStatus','SHA-256 '+result.sha256);
 }
 const data=settingsPayload();data.prevent_duplicate=true;data.allow_duplicate=$('allowDuplicateModel').checked;
 // Do not freeze an invalid split into a shared, immutable room descriptor.
 const preflight=await api('preflightDatasets',{sources:data.sources});
 if(preflight.warnings?.length)notify('データセットの注意: '+preflight.warnings.join(' / '));
 const saved=await api('save',data);
 $('room').value=saved.room;setText('fingerprint','SHA-256 '+saved.sha256);
 selected={room_id:saved.room,model:data.model,revision:data.revision,datasets:sources.map(s=>s.repo),task:data.task,local:true,online:0};
 selectedByUser=true;activatedRoom=saved.room;if(!modelScoped(selected))$('modelScope').value='all';if(get('modelActivity')==='favorites'&&!favoriteRoom(selected))$('modelActivity').value='active';await loadPeerData(saved.room);$('allowDuplicateModel').checked=false;
 setText('newModelStatus','モデル設定保存済み · WAN登録待ち · ID '+saved.room.slice(0,12));
 notify(t('modelSaved')+' · '+data.model);
 // A disconnected VPS must not prevent local creation or block the UI for ten seconds.
 void registerSavedModel(saved.room,data.ws,get('visibility')==='public').then(reg=>{
   if(activatedRoom===saved.room)
     setText('newModelStatus',reg?'WAN登録完了 · ID '+saved.room.slice(0,12):'WAN登録失敗・再試行可 · ID '+saved.room.slice(0,12));
 });
 try{await refreshModels();}catch(e){notify('保存は成功しましたが一覧更新に失敗: '+String(e.message||e),true);}
 void refreshAutoPlan().catch(()=>{});
 return saved;
}
let draftPromise=null;
async function prepareNewDraft(){
  peerPtSources=[];$('peerPtMode').value='room';updatePeerPtStatus();peerDataState=null;peerSummary();
  if(draftPromise)return draftPromise;
  draftPromise=(async()=>{
    const room=(await api('newRoom')).room;
    if(!/^[A-Za-z0-9_-]{24,64}$/.test(room))throw Error('Invalid generated room');
    $('room').value=room;
    mixedPinnedPolicy=null;applyMixed({enabled:false});$('trainReinitEvery').value='20';$('trainReinitEvery').readOnly=false;setText('trainAutoRefresh','20 publishes');
    // A new room uses the upgraded architecture policy, even after loading a legacy room.
    // applyManifest() above still restores legacy room scope verbatim on JOIN.
    $('adapterScope').value='architecture';
    activatedRoom=null;selectedByUser=false;codePath='';setText('fingerprint','—');setText('newModelStatus','');
  })();
  try{await draftPromise;}finally{draftPromise=null;}
}
let modelSaveInProgress=false;
$('save').addEventListener('click',safe('Create model',async()=>{
 if(modelSaveInProgress)return;
 modelSaveInProgress=true;const button=$('save');button.disabled=true;
 setText('newModelStatus','保存しています…');
 try{await saveModel();navigate('models');}
 catch(e){setText('newModelStatus',String(e.message||e));throw e;}
 finally{button.disabled=false;modelSaveInProgress=false;}
}));
function syncCreationMode(setDefault=true){const mode=get('creationMode');const init=$('modelInitialization');if(mode!=='weights'){init.value='config';init.disabled=true;}else{init.disabled=false;if(setDefault||init.value==='config')init.value='pretrained';}const tokFields=$('tokenizerFields');tokFields.hidden=mode!=='code';const editor=$('codeEditor');editor.disabled=false;editor.readOnly=false;$('codeUpload').disabled=false;if(mode==='code'&&!editor.value.trim()&&setDefault){editor.value='from transformers import GPT2Config\n\ndef build_config():\n    return GPT2Config(vocab_size=50257, n_positions=512, n_embd=256, n_layer=6, n_head=8)\n';}setText('codeStatus',mode==='code'?('Python Config · '+(codePath?'registered':'edit to define')):(mode==='architecture'?'Built-in HF architecture · no source execution':'Pretrained checkpoint'));}
$('creationMode').addEventListener('change',()=>{codePath='';syncCreationMode();});
// A click into the Python editor is an explicit opt-in to code-design mode.
$('codeEditor').addEventListener('focus',()=>{if(get('creationMode')!=='code'){$('creationMode').value='code';codePath='';syncCreationMode(false);}});
$('codeEditor').addEventListener('input',()=>{codePath='';setText('codeStatus','Unsaved Python changes');});
$('codeEditor').addEventListener('keydown',e=>{if(e.key!=='Tab'||e.ctrlKey||e.metaKey||e.altKey)return;e.preventDefault();const ed=e.currentTarget,start=ed.selectionStart,end=ed.selectionEnd;ed.setRangeText('    ',start,end,'end');ed.dispatchEvent(new Event('input',{bubbles:true}));});
$('registerRoom').addEventListener('click',safe('Publish model',async()=>{
 const room=activatedRoom||selected?.room_id;
 if(!room)throw Error('先にモデルを作成または選択してください');
 await registerSavedModel(room,get('ws'),get('visibility')==='public');
}));
$('pickDatasets').addEventListener('click',()=>navigate('datasets'));
$('codeUpload').addEventListener('change',safe('Code',async()=>{const file=$('codeUpload').files[0];if(!file)return;if(file.size>256*1024)throw Error('Code is over 256KiB');$('codeEditor').value=await file.text();codePath='';}));
// The same schema as room_manifest.validate_hf_sources: validate *before*
// mutating the shared draft. The Hub inspection checks config/split metadata,
// not the dataset's physical columns or training compatibility.
const hfRepoPattern=/^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$/;
const hfPartPattern=/^[A-Za-z0-9_./:+-]{1,120}$/;
const hfColumnPattern=/^[A-Za-z_][A-Za-z0-9_.-]{0,79}$/;
function parseDatasetColumns(raw){
 const columns=Object.create(null);
 for(const part of String(raw||'').split(',')){
   const pieces=part.split('=');
   if(pieces.length!==2)throw Error('列マッピングは text=text または input=prompt,target=response 形式で指定してください');
   const key=pieces[0].trim(),value=pieces[1].trim();
   if(!hfColumnPattern.test(key)||!hfColumnPattern.test(value)||Object.hasOwn(columns,key))throw Error('列マッピングのキーまたは列名が不正です');
   columns[key]=value;
 }
 const keys=Object.keys(columns).sort().join(',');
 if(!['text','input,target','label,text'].includes(keys))throw Error('列は text / input+target / text+label の組み合わせのみ対応しています');
 return columns;
}
function validateDatasetSpec(entry){
 const opts={repo:String(entry.repo||'').trim(),revision:String(entry.revision??'main').trim(),config:String(entry.config||'').trim()||null,
   split:String(entry.split??'__all__').trim(),columns:{...(entry.columns||{})},weight:Number(entry.weight)};
 if(!hfRepoPattern.test(opts.repo))throw Error('Dataset repository は organization/name 形式にしてください');
 for(const value of [opts.revision,opts.split,...(opts.config?[opts.config]:[])])
   if(!hfPartPattern.test(value)||value.includes('..'))throw Error('Revision・Config・Split の形式が不正です');
 if(!Number.isFinite(opts.weight)||opts.weight<=0||opts.weight>100)throw Error('混合ウェイトは 0 より大きく 100 以下にしてください');
 opts.columns=parseDatasetColumns(Object.entries(opts.columns).map(([k,v])=>k+'='+v).join(','));
 return opts;
}
const datasetIdentity=s=>[s.repo,s.revision,s.config||'',s.split].join('\0');
function appendDataset(entry,editing=-1){
 const opts=validateDatasetSpec(entry);
 if(sources.some((s,i)=>i!==editing&&datasetIdentity(s)===datasetIdentity(opts)))throw Error(t('datasetDuplicate'));
 if(editing<0&&sources.length>=12)throw Error(t('datasetLimit'));
 if(editing>=0){if(editing>=sources.length)throw Error('編集対象のデータセットが見つかりません');sources[editing]=opts;}
 else sources.push(opts);
 drawSources();notify((editing>=0?'データセットを更新しました':t('datasetAdded'))+' · '+opts.repo);return true;
}
function recommendedPtVariant(variants){
 if(!variants?.length)return null;
 const configs=[...new Set(variants.map(v=>v.config))];
 if(configs.length!==1)return null;
 return variants.find(v=>v.split==='train')||variants.find(v=>v.split==='train_01')||variants[0];
}
// A real <select>, populated from the Hub metadata for the selected config.
// Draft values remain visible as unverified options until inspection succeeds.
const ALL_HF_SPLITS='__all__';
// Always offer the all-splits mode even when Hub metadata cannot be fetched.
// The sentinel is resolved by the Python streaming loader, not sent as an HF split name.
function updateSplitChoices(id, choices, preferred=ALL_HF_SPLITS){
 const distinct=[...new Set((choices||[]).map(String).filter(Boolean))].filter(s=>s!==ALL_HF_SPLITS);
 const desired=String(preferred||ALL_HF_SPLITS);
 const list=[ALL_HF_SPLITS,...distinct];
 if(!distinct.length&&desired!==ALL_HF_SPLITS&&!list.includes(desired))list.push(desired);
 const current=list.includes(desired)?desired:ALL_HF_SPLITS;
 $(id).replaceChildren(...list.map(v=>{
  const option=create('option');option.value=v;
  option.textContent=v===ALL_HF_SPLITS?'すべてのSplit（既定）':
    (distinct.includes(v)?v:'保存済み: '+v+'（候補取得待ち）');
  return option;
 }));
 $(id).value=current;
 return current;
}
function selectedPtSplit(selectId,manualId){
 return String(get(manualId)||'').trim()||get(selectId)||ALL_HF_SPLITS;
}
const mixedSplitVariants={Sft:null,Ppo:null};
function updateMixedSplitOptions(tag){
 const variants=mixedSplitVariants[tag];
 const config=get('mix'+tag+'HfConfig');
 const relevant=(variants||[]).filter(v=>!config||v.config===config);
 const selected=updateSplitChoices('mix'+tag+'HfSplitChoice',relevant.map(v=>v.split),get('mix'+tag+'HfSplit'));
 $('mix'+tag+'HfSplit').value=selected;
}
let newPtVariants=null;
let datasetVariants=null;
function updateNewPtSplitForConfig(){
 if(!newPtVariants)return;
 const config=get('newPtConfig');
 const variants=newPtVariants.filter(v=>!config||v.config===config);
 updateSplitChoices('newPtSplit',variants.map(v=>v.split),get('newPtSplit'));
}
function updateDatasetSplitForConfig(){
 if(!datasetVariants)return;
 const config=get('config');
 const variants=datasetVariants.filter(v=>!config||v.config===config);
 updateSplitChoices('split',variants.map(v=>v.split),get('split'));
}
let newPtEditing=-1;
let refreshObjectiveSummary=()=>{};
function fillNewPtEditor(src=null,index=-1){
 newPtEditing=index;
 $('newPtRepo').value=src?.repo||'';
 $('newPtRevision').value=src?.revision||'main';
 $('newPtConfig').value=src?.config||'';
 newPtVariants=null;
 updateSplitChoices('newPtSplit',[],src?.split||ALL_HF_SPLITS);
 $('newPtSplitManual').value='';
 $('newPtWeight').value=String(src?.weight??1);
 $('newPtColumns').value=Object.entries(src?.columns||{text:'text'}).map(([k,v])=>k+'='+v).join(',');
 $('newPtEditorTitle').textContent=index>=0?'PTデータセットを編集':'＋ PTデータセットを直接追加';
 $('newPtApply').textContent=index>=0?'変更を保存':'追加する';
 $('newPtEditorNote').textContent='列名はHubのデータセット構造と一致する必要があります。';
 $('newPtEditor').open=true;
}
function newPtForm(){return {repo:get('newPtRepo'),revision:get('newPtRevision'),config:get('newPtConfig')||null,split:selectedPtSplit('newPtSplit','newPtSplitManual'),weight:Number(get('newPtWeight')),columns:parseDatasetColumns(get('newPtColumns'))};}
function updateNewObjectiveQuick(){
 if(!$('newSftOn'))return;
 $('newSftOn').checked=get('mixSftEnabled')==='on';$('newPpoOn').checked=get('mixPpoEnabled')==='on';
 for(const [tag,summaryId] of [['Sft','newSftSummary'],['Ppo','newPpoSummary']]){
   const enabled=get('mix'+tag+'Enabled')==='on',hf=get('mix'+tag+'Source')==='hf';
   const repo=hf?get('mix'+tag+'HfRepo'):get('mix'+tag+'Path');
   $(summaryId).textContent=enabled?(repo||'ON · データ未設定'):'OFF';
   $(summaryId).title=repo||'';
 }
 let validation='';
 if(!get('model'))validation='モデルを選択してください';
 else if(!sources.length)validation='PTデータセットを1件以上追加してください';
 else if(get('mixSftEnabled')==='on'&&!(get('mixSftSource')==='hf'?get('mixSftHfRepo'):get('mixSftPath')))validation='SFTのデータセットを選んでください';
 else if(get('mixPpoEnabled')==='on'&&!(get('mixPpoSource')==='hf'?get('mixPpoHfRepo'):get('mixPpoPath')))validation='PPOのデータセットを選んでください';
 else validation='作成準備完了 · データセット '+sources.length+' 件';
 setText('newDraftChecklist',validation);refreshObjectiveSummary();
}
function drawSources(){
 if($('mixPtDataset'))syncMixed();
 setText('draftCount',sources.length+' / 12');setText('newPtCount',sources.length+' / 12 · '+(sources.length?('ウェイト合計 '+sources.reduce((v,s)=>v+Number(s.weight),0).toFixed(2)):'データ未選択'));
 const root=$('draftDatasetCards'),inline=$('newPtSources');root.replaceChildren();inline.replaceChildren();
 if(!sources.length){root.append(create('div','empty',t('noDataset')));inline.append(create('p','tiny muted','PTデータセットがまだありません。Hubから選択、または以下で直接追加してください。'));}
 sources.forEach((src,i)=>{
   const r=create('div','draft-row');const names=create('div','truncate');names.append(create('strong','',src.repo));names.append(create('div','tiny muted',src.split+' · ×'+src.weight));
   const del=create('button','', '×');del.setAttribute('aria-label','Remove dataset');del.addEventListener('click',()=>{sources.splice(i,1);if(newPtEditing===i)fillNewPtEditor();else if(newPtEditing>i)newPtEditing--;drawSources();});r.append(names,del);root.append(r);
   const item=create('div','new-pt-item');const meta=create('div','new-pt-meta');meta.append(create('strong','truncate',src.repo));
   meta.append(create('small','muted',([src.config||'default',src.split,'×'+src.weight,Object.entries(src.columns).map(([k,v])=>k+'='+v).join(',')].join(' · '))));
   const actions=create('div','new-pt-actions');const edit=create('button','secondary','編集');edit.type='button';edit.setAttribute('aria-label','Edit dataset '+src.repo);edit.addEventListener('click',()=>{fillNewPtEditor(src,i);$('newPtRepo').focus?.();});
   const remove=create('button','secondary','削除');remove.type='button';remove.setAttribute('aria-label','Remove dataset '+src.repo);remove.addEventListener('click',()=>{sources.splice(i,1);if(newPtEditing===i)fillNewPtEditor();else if(newPtEditing>i)newPtEditing--;drawSources();});
   actions.append(edit,remove);item.append(meta,actions);inline.append(item);
 });
 taglist($('newDatasetTags'),sources.map(s=>s.repo));updateNewObjectiveQuick();
}
$('newPtApply').addEventListener('click',safe('PT dataset',async()=>{
 try{appendDataset(newPtForm(),newPtEditing);fillNewPtEditor();$('newPtEditor').open=false;}
 catch(e){$('newPtEditorNote').textContent=String(e.message||e);throw e;}
}));
$('newPtCancel').addEventListener('click',()=>{fillNewPtEditor();$('newPtEditor').open=false;});
$('newPtBrowse').addEventListener('click',safe('PT Hub',()=>openHubPicker('pt',$('newPtBrowse'))));
$('newPtPin').addEventListener('click',safe('Dataset pin',async()=>{
 const repo=get('newPtRepo');if(!hfRepoPattern.test(repo))throw Error('正しいHub repositoryを指定してください');
 setText('newPtEditorNote','現在のHubコミットを取得中…');
 const info=await api('mixPinDataset',{repo});
 if(!/^[a-f0-9]{40}$/i.test(info.revision||''))throw Error('Hubから固定コミットSHAを取得できませんでした');
 $('newPtRevision').value=info.revision;
 const variants=Array.isArray(info.variants)?info.variants:[];
 const chosen=recommendedPtVariant(variants);
 newPtVariants=variants;
 if(chosen)$('newPtConfig').value=chosen.config||'';
 updateNewPtSplitForConfig();
 setText('newPtEditorNote','SHAを固定: '+info.revision.slice(0,12)+' · '+(variants.length?'全Splitを既定に設定しました。個別Splitも選べます。':'候補がない場合も全Splitを利用できます。'));
}));
$('newPtInspect').addEventListener('click',safe('Dataset inspect',async()=>{
 const repo=get('newPtRepo'),revision=get('newPtRevision')||'main';
 if(!hfRepoPattern.test(repo))throw Error('先に正しいHub repositoryを入力してください');
 setText('newPtEditorNote','HubのConfig / Splitを確認中…');
 const info=await api('inspect',{repo,revision});const variants=Array.isArray(info.variants)?info.variants:[];
 const configs=[...new Set(variants.map(v=>v.config).filter(Boolean))];
 const activeConfig=get('newPtConfig')||(configs.length===1?configs[0]:null);
 const splits=[...new Set(variants.filter(v=>!activeConfig||v.config===activeConfig).map(v=>v.split).filter(Boolean))];
 $('newPtConfigs').replaceChildren(...configs.map(c=>{const n=create('option');n.value=c;return n;}));
 newPtVariants=variants;
 $('newPtSplits').replaceChildren(...splits.map(c=>{const n=create('option');n.value=c;return n;}));
 if(configs.length===1)$('newPtConfig').value=configs[0];
 updateNewPtSplitForConfig();
 setText('newPtEditorNote',!variants.length?'HubからConfig/Splitを取得できません。入力値を確認してください。':configs.length>1?'Config候補が複数あります。選択してから保存してください。':'Config/Splitを取得しました。Split候補: '+splits.join(', ')+'。列名は別途確認が必要です。');
}));
$('newPtConfig').addEventListener('input',updateNewPtSplitForConfig);
$('newPtSplit').addEventListener('change',()=>{$('newPtSplitManual').value='';});
$('split').addEventListener('change',()=>{$('datasetSplitManual').value='';});
for(const id of ['newPtRepo','newPtRevision'])$(''+id).addEventListener('input',()=>{newPtVariants=null;updateSplitChoices('newPtSplit',[],ALL_HF_SPLITS);setText('newPtEditorNote','Repository/Revisionが変わりました。Config / Splitを調べてください。');});
for(const [tag,key] of [['Sft','sft'],['Ppo','ppo']]){
 $('new'+tag+'On').addEventListener('change',()=>{
   $('mix'+tag+'Enabled').value=$('new'+tag+'On').checked?'on':'off';
   if(tag==='Sft'&&!$('newSftOn').checked)$('mixPrefEnabled').value='off';
   $('mixEnabled').value=(get('mixSftEnabled')==='on'||get('mixPpoEnabled')==='on'||get('mixPrefEnabled')==='on')?'on':'off';
   syncMixed();updateNewObjectiveQuick();
 });
 $('new'+tag+'Browse').addEventListener('click',safe(tag+' Hub',()=>openHubPicker(key,$('new'+tag+'Browse'))));
}
$('model').addEventListener('input',updateNewObjectiveQuick);
$('addDataset').addEventListener('click',safe('Dataset',async()=>{appendDataset({repo:get('repo'),config:get('config')||null,revision:get('ds_revision'),split:selectedPtSplit('split','datasetSplitManual'),weight:Number(get('weight')),columns:parseDatasetColumns(get('columns'))});}));
function drawHub(){const pages=Math.max(1,Math.ceil(hubResults.length/5));datasetsPage=Math.min(datasetsPage,pages-1);const root=$('hfResults');root.replaceChildren();for(const x of hubResults.slice(datasetsPage*5,(datasetsPage+1)*5)){
  const item=create('div','hf-card');const meta=create('div','truncate');meta.append(create('strong','',x.id));meta.append(create('small','',Math.round(m(x.downloads)).toLocaleString()+' downloads'+(x.gated?' · gated':'')));
  const b=create('button','secondary',t('download'));b.type='button';b.addEventListener('click',safe('Dataset',async()=>{
    // Resolve actual Hub configs/splits instead of assuming that every repo has a train split.
    $('repo').value=x.id;$('ds_revision').value=x.revision||'main';$('datasetSplitManual').value='';
    const info=await api('inspect',{repo:x.id,revision:x.revision||'main'}).catch(e=>({error:e.message,variants:[]}));
    const variants=Array.isArray(info.variants)?info.variants:[];
    const cfgs=[...new Set(variants.map(v=>v.config))].filter(Boolean);
    const splits=[...new Set(variants.map(v=>v.split))].filter(Boolean);
    $('datasetConfigs').replaceChildren(...cfgs.map(c=>{const z=create('option');z.value=c;return z;}));
    datasetVariants=variants;
    $('datasetSplits').replaceChildren(...splits.map(c=>{const z=create('option');z.value=c;return z;}));
    $('config').value=cfgs.length===1?cfgs[0]:'';
    updateDatasetSplitForConfig();
    $('datasetInspectNote').textContent=info.error?('Hub inspection unavailable: '+info.error+'; check config/split before adding.'):(cfgs.length>1?'Multiple configurations available — choose a config and click Add dataset.':!variants.length?'No config/split metadata available — verify fields and click Add dataset.':'HubのSplit候補を取得しました。既定は全Split（validation/testも含む）です。列を確認してください。');
    if(cfgs.length>1||!variants.length){$('config').focus();return;}
    appendDataset({repo:x.id,revision:x.revision||'main',config:cfgs[0]||null,split:$('split').value,columns:{text:'text'},weight:1});
  }));item.append(meta,b);root.append(item);
 }if(!hubResults.length)root.append(create('div','empty',t('searchToStart')));setText('datasetCount',hubResults.length+' datasets');setPageControls('dataset',datasetsPage,pages,hubResults.length);}
let datasetsSearchSequence=0;
async function searchDatasets(){const ticket=++datasetsSearchSequence;setText('datasetCount','Searching...');const result=await api('hubDiscover',{role:'pt',query:get('datasetQuery'),scope:'recommended'});if(ticket!==datasetsSearchSequence)return;hubResults=(result.candidates||[]).map(x=>({...x,revision:x.revision||'main'}));datasetsPage=0;drawHub();}
$('config').addEventListener('input',updateDatasetSplitForConfig);
for(const id of ['repo','ds_revision'])$(id).addEventListener('input',()=>{datasetVariants=null;updateSplitChoices('split',[],ALL_HF_SPLITS);setText('datasetInspectNote','Repository/Revisionが変わりました。HubでSplitを再確認してください。');});
$('searchDatasets').addEventListener('click',safe('Datasets',searchDatasets));$('datasetQuery').addEventListener('keydown',e=>{if(e.key==='Enter')void safe('Datasets',searchDatasets)();});$('datasetPrev').addEventListener('click',()=>{datasetsPage=Math.max(0,datasetsPage-1);drawHub();});$('datasetNext').addEventListener('click',()=>{datasetsPage++;drawHub();});
// v70: one accessible browser for purpose-specific Hub suggestions.
// Default candidates are fetched immediately on open; they are NEVER treated as
// compatibility-verified until model loading / dataset mapping succeeds.
const hubPurposes={model:'BASE MODEL · Hugging Faceモデル',pt:'PRETRAINING · テキストコーパス',sft:'SFT · 指示応答データ',ppo:'PPO · プロンプト / 選好データ',reward:'REWARD · 回答評価モデル',critic:'CRITIC · 価値関数モデル'};
let hubPickerRole=null,hubPickerSequence=0,hubPickerReturn=null,hubPickerChoosing=false;
function closeHubPicker(){if($('hubPicker').hidden)return;$('hubPicker').hidden=true;hubPickerRole=null;hubPickerSequence++;hubPickerChoosing=false;clearTimeout(hubPickerDebounce);if(hubPickerReturn&&typeof hubPickerReturn.focus==='function')hubPickerReturn.focus();}
function hubPickerStatus(msg){setText('hubPickerNotice',msg);}
async function loadHubPicker(){
 const role=hubPickerRole;if(!role)return;
 const ticket=++hubPickerSequence;const query=get('hubPickerQuery'),scope=get('hubPickerScope');
 setText('hubPickerCount','Loading…');$('hubPickerResults').replaceChildren(create('div','empty','Hubの候補を読み込み中…'));
 hubPickerStatus('用途に対応する公開メタデータから候補を抽出しています。実行互換性は未確認です。');
 try{
  const result=await api('hubDiscover',{role,query,scope,...(role==='model'?{task:get('task')}:{})});if(ticket!==hubPickerSequence||role!==hubPickerRole)return;
  const results=result.candidates||[];const root=$('hubPickerResults');root.replaceChildren();
  if(!results.length)root.append(create('div','empty','候補がありません。検索語を変更するか「Hubを広く検索」を選んでください。'));
  for(const item of results){
   const row=create('button','hub-candidate');row.type='button';
   const left=create('div','hub-candidate-content');left.append(create('strong','',item.id),create('small','',item.reason||'形式の確認が必要です'));
   const aside=create('div','hub-candidate-aside');aside.append(create('span','',item.kind==='dataset'?'DATASET':'MODEL'));
   aside.append(create('span','',Number(item.downloads||0).toLocaleString()+' downloads'));
   if(item.gated)aside.append(create('span','hub-gated','要アクセス許可'));
   row.append(left,aside);row.addEventListener('click',safe('Hub candidate',async()=>{
    if(hubPickerChoosing)return;
    const selectedAt=hubPickerSequence;
    hubPickerChoosing=true;row.disabled=true;
    try{await chooseHubCandidate(role,item,selectedAt);}
    finally{row.disabled=false;if(hubPickerSequence===selectedAt)hubPickerChoosing=false;}
   }));root.append(row);
  }
  setText('hubPickerCount',results.length+' candidates · '+(scope==='recommended'?'用途別に絞り込み':'広範囲'));
  hubPickerStatus((role==='model'?'モデル候補はメタデータによる検索結果です。対応アーキテクチャ・メモリ要件・ライセンスを確認してください。':'検索結果は用途から推定した候補です。SFT/PPOは列設定、Reward/Criticは学習済みのスカラーヘッドを別途検証してください。')+(result.partial_errors?.length?' · 部分的なHub検索失敗あり':'') );
 }catch(e){if(ticket!==hubPickerSequence)return;setText('hubPickerCount','検索失敗');$('hubPickerResults').replaceChildren(create('div','empty','Hubに接続できません。ネットワークまたはログインを確認してください。'));hubPickerStatus(String(e.message||e));}
}
async function openHubPicker(role,trigger){if(!hubPurposes[role])throw Error('Invalid Hub purpose');hubPickerReturn=trigger||null;hubPickerRole=role;$('hubPicker').hidden=false;
 setText('hubPickerPurpose','HUGGING FACE / '+role.toUpperCase());setText('hubPickerTitle',hubPurposes[role]);
 setText('hubPickerHelp',role==='model'?'Hugging Faceの公開モデルを検索します。選択時にモデルIDと取得できたコミットSHAを設定します。実行互換性は別途検証してください。':role==='critic'?'学習済みの価値ヘッドが必要です。Reward ModelとCriticは同一ではありません。':role==='ppo'?'PPOではプロンプト列が必要です。外部Reward Modelを使う場合、正解列は不要です。':role==='sft'?'プロンプトと回答の列を確認してください。':role==='reward'?'スカラー報酬ヘッドの存在を確認してください。':'テキスト列と学習splitを確認してください。');
 $('hubPickerQuery').value='';$('hubPickerScope').value='recommended';$('hubPickerQuery').focus();await loadHubPicker();
}
async function chooseHubCandidate(role,item,selectedAt){
 const stillCurrent=()=>!$('hubPicker').hidden&&hubPickerRole===role&&hubPickerSequence===selectedAt;
 if(hubPickerReturn?.peerDataChoose){const target=hubPickerReturn;const info=await api(role==='critic'||role==='reward'?'rewardInspect':'mixPinDataset',{repo:item.id});if(stillCurrent()&&target.peerDataCurrent()){target.peerDataChoose(info);closeHubPicker();}return;}
 if(role==='model'){
  $('model').value=item.id;
  $('revision').value=item.revision||'main';
  lastModelForRevision=item.id;
  if(get('creationMode')==='weights'){
    $('modelInitialization').value='pretrained';
    $('trainStreamingBase').value='on';
  }
  // A model change must never silently inherit a previous custom tokenizer.
  $('tokenizerModel').value=item.id;
  $('tokenizerRevision').value=item.revision||'main';
  closeHubPicker();
  notify('モデルを選択 · '+item.id+' · '+(item.revision?'コミットSHAを固定':'revision=main（更新される可能性あり）'));
  void refreshAutoPlan().catch(()=>{});
  return;
 }
 if(role==='pt'){
  const info=await api('mixPinDataset',{repo:item.id});if(!stillCurrent())return;const options=info.variants||[];
  const chosen=recommendedPtVariant(options);
  if(currentTab==='new'){
    fillNewPtEditor({repo:info.repo,revision:info.revision,config:chosen?.config||'',split:ALL_HF_SPLITS,columns:{text:'text'},weight:1});
    newPtVariants=options;
    updateNewPtSplitForConfig();
    $('newPtEditorNote').textContent=options.length?'既定は全Splitです。個別選択可能: '+options.map(x=>x.split).join(', ')+'。列名を確認してください。':(info.metadata_warning||'Hub候補がありません。全Splitを選択可能です。');
    closeHubPicker();$('newPtRepo').focus?.();return;
  }
  $('repo').value=info.repo;$('ds_revision').value=info.revision;
  datasetVariants=options;
  $('config').value=chosen?.config||'';
  $('datasetSplitManual').value='';updateSplitChoices('split',options.filter(v=>!get('config')||v.config===get('config')).map(v=>v.split),ALL_HF_SPLITS);
  $('datasetInspectNote').textContent='既定は全Split（validation/testも含む）。個別指定も可能です。Config・列名を確認してください。'+(options.length>1?' 複数のconfigがあります。':'');
  closeHubPicker();$('repo').focus();return;
 }
 if(role==='sft'||role==='ppo'){
  const info=await api('mixPinDataset',{repo:item.id});if(!stillCurrent())return;const tag=role==='sft'?'Sft':'Ppo';
  $('mix'+tag+'Source').value='hf';$('mix'+tag+'HfRepo').value=info.repo;$('mix'+tag+'HfRevision').value=info.revision;
  const variants=info.variants||[],train=variants.filter(v=>v.split==='train');const chosen=train.length===1?train[0]:variants.length===1?variants[0]:null;
  mixedSplitVariants[tag]=variants;
  if(chosen){$('mix'+tag+'HfConfig').value=chosen.config;$('mix'+tag+'HfSplit').value=ALL_HF_SPLITS;}
  else{$('mix'+tag+'HfConfig').value='';$('mix'+tag+'HfSplit').value=ALL_HF_SPLITS;}
  updateMixedSplitOptions(tag);
  $('mix'+tag+'Advanced').open=!chosen;setText('mix'+tag+'HfStatus','Commit固定: '+info.revision.slice(0,12)+' · 全Splitを既定に設定しました。'+(info.metadata_warning||'列名を確認してください。'));
  if(currentTab==='new'){
    $('mix'+tag+'Enabled').value='on';$('mixEnabled').value='on';
  }
  syncMixed();updateNewObjectiveQuick();closeHubPicker();
  if(currentTab==='new')$('new'+tag+'Browse').focus?.();else $('mix'+tag+'HfPrompt').focus();return;
 }
 const info=await api('rewardInspect',{repo:item.id});if(!stillCurrent())return;if(role==='reward'){
  $('mixPpoReward').value='hf_model';$('mixRewardModelId').value=info.id;$('mixRewardRevision').value=info.revision;
  syncMixed();closeHubPicker();$('mixRewardOutput').focus();
 }else{
  $('mixCriticKind').value='hf';$('mixCriticHfRepo').value=info.id;$('mixCriticHfRevision').value=info.revision;
  syncMixed();closeHubPicker();$('mixCriticHfLoader').focus();
 }
 notify('選択しました · '+info.id+' @ '+info.revision.slice(0,12)+' · 実行互換性は要検証');
}
$('pickBaseModel').addEventListener('click',safe('Model picker',()=>openHubPicker('model',$('pickBaseModel'))));
$('hubPickerClose').addEventListener('click',closeHubPicker);$('hubPickerBackdrop').addEventListener('click',closeHubPicker);
$('hubPickerSearch').addEventListener('click',safe('Hub browser',loadHubPicker));$('hubPickerScope').addEventListener('change',safe('Hub filter',loadHubPicker));
let hubPickerDebounce=null;
$('hubPickerQuery').addEventListener('input',()=>{hubPickerSequence++;clearTimeout(hubPickerDebounce);hubPickerDebounce=setTimeout(()=>{void safe('Hub browser',loadHubPicker)();},480);});
$('hubPickerQuery').addEventListener('keydown',e=>{if(e.key==='Enter'){clearTimeout(hubPickerDebounce);void safe('Hub browser',loadHubPicker)();}});
if(typeof document.addEventListener==='function')document.addEventListener('keydown',e=>{
 if($('hubPicker').hidden)return;
 if(e.key==='Escape'){e.preventDefault();closeHubPicker();return;}
 if(e.key==='Tab'){
  const items=Array.from($('hubPicker').querySelectorAll('input,select,button')).filter(x=>!x.disabled&&x.offsetParent!==null);
  if(!items.length)return;
  if(e.shiftKey&&document.activeElement===items[0]){e.preventDefault();items[items.length-1].focus();}
  else if(!e.shiftKey&&document.activeElement===items[items.length-1]){e.preventDefault();items[0].focus();}
 }
});
$('ptHubBrowse').addEventListener('click',safe('PT Hugging Face',()=>openHubPicker('pt',$('ptHubBrowse'))));

// Local paths are per-peer and must never appear in a public room manifest.
let mixedPinnedPolicy=null;
const mixedIds={rl_algorithm:'mixRlAlgorithm',grpo_group_size:'mixGrpoGroup',sft_hf_repo:'mixSftHfRepo',sft_hf_revision:'mixSftHfRevision',sft_hf_config:'mixSftHfConfig',sft_hf_split:'mixSftHfSplit',sft_hf_prompt_column:'mixSftHfPrompt',sft_hf_response_column:'mixSftHfOther',sft_hf_rejected_column:'mixSftHfRejected',ppo_hf_repo:'mixPpoHfRepo',ppo_hf_revision:'mixPpoHfRevision',ppo_hf_config:'mixPpoHfConfig',ppo_hf_split:'mixPpoHfSplit',ppo_hf_prompt_column:'mixPpoHfPrompt',ppo_hf_reference_column:'mixPpoHfOther',sft_jsonl:'mixSftPath',ppo_jsonl:'mixPpoPath',critic_init:'mixCriticInit',critic_hf_repo:'mixCriticHfRepo',critic_hf_revision:'mixCriticHfRevision',critic_hf_loader:'mixCriticHfLoader',critic_hf_device:'mixCriticHfDevice',critic_hf_max_length:'mixCriticHfMaxLength',critic_hf_head_init:'mixCriticHfHeadInit',
  mixed_actor_grad_norm:'mixActorGradNorm',pt_weight:'mixPtWeight',sft_weight:'mixSftWeight',ppo_weight:'mixPpoWeight',
  ppo_clip:'mixPpoClip',ppo_kl_coef:'mixPpoKl',ppo_value_coef:'mixValueCoef',
  ppo_gamma:'mixGamma',ppo_gae_lambda:'mixGaeLambda',ppo_max_tokens:'mixPpoTokens',
  ppo_reuse:'mixPpoReuse',ppo_adv_norm:'mixPpoAdvNorm',ppo_target_kl:'mixPpoTargetKl',ppo_kl_horizon:'mixPpoKlHorizon',ppo_entropy_coef:'mixPpoEntropyCoef',ppo_critic_grad_norm:'mixPpoCriticGradNorm',ppo_reference_aux_coef:'mixPpoReferenceAux',sft_label_smoothing:'mixSftLabelSmoothing',sft_pref_coef:'mixSftPrefCoef',sft_pref_beta:'mixSftPrefBeta',sft_pref_margin:'mixSftPrefMargin',ppo_reward:'mixPpoReward',critic_offpolicy:'mixCriticOffpolicy',
  reward_model_id:'mixRewardModelId',reward_model_revision:'mixRewardRevision',
  reward_model_device:'mixRewardDevice',reward_model_loader:'mixRewardLoader',reward_model_output:'mixRewardOutput',reward_model_format:'mixRewardFormat',
  reward_model_index:'mixRewardIndex',reward_model_scale:'mixRewardScale',
  reward_model_max_length:'mixRewardMaxLength',critic_kind:'mixCriticKind',
  critic_hidden:'mixCriticHidden',critic_lr:'mixCriticLr'};
const mixedNumeric=new Set(['grpo_group_size','mixed_actor_grad_norm','ppo_target_kl','ppo_kl_horizon','ppo_entropy_coef','ppo_critic_grad_norm','ppo_reference_aux_coef','sft_label_smoothing','sft_pref_coef','sft_pref_beta','sft_pref_margin','pt_weight','sft_weight','ppo_weight','ppo_clip','ppo_kl_coef',
  'ppo_value_coef','ppo_gamma','ppo_gae_lambda','ppo_max_tokens','ppo_reuse',
  'critic_hidden','critic_lr','critic_hf_max_length','reward_model_index','reward_model_scale','reward_model_max_length']);
const mixedInt=new Set(['grpo_group_size','ppo_kl_horizon','ppo_max_tokens','ppo_reuse','critic_hidden','critic_hf_max_length','reward_model_index','reward_model_max_length']);
function syncMixed(){const grpo=get('mixRlAlgorithm')==='grpo';$('mixGrpoGroup').disabled=!grpo;$('mixCriticSegment').hidden=grpo;for(const id of ['mixPpoKl','mixPpoReuse','mixPpoAdaptiveKl','mixPpoReferenceAux','mixValueCoef','mixGamma','mixGaeLambda','mixPpoAdvNorm','mixPpoTargetKl','mixPpoKlHorizon','mixPpoEntropyCoef','mixPpoCriticGradNorm'])$(id).disabled=grpo;for(const x of ['Sft','Ppo']){const hf=get('mix'+x+'Source')==='hf';$('mix'+x+'Hub').hidden=!hf;$('mix'+x+'Local').hidden=hf;}const on=get('mixEnabled')==='on';$('mixFields').hidden=!on;const k=get('mixCriticKind');$('mixCriticHidden').disabled=k!=='mlp';$('mixCriticHub').hidden=k!=='hf';$('mixCriticLocalInit').hidden=k==='hf';
  $('mixRewardFields').hidden=get('mixPpoReward')!=='hf_model';setText('mixPtDataset',sources.map(x=>x.repo+' ['+x.split+']').join(', ')||'No PT dataset');
 const summary=[['PT',sources.length?sources.length+' dataset(s)':'not selected'],['SFT',get('mixSftSource')==='hf'?get('mixSftHfRepo')||'not selected':'local JSONL'],['PPO',get('mixPpoSource')==='hf'?get('mixPpoHfRepo')||'not selected':'local JSONL'],['Reward',get('mixPpoReward')==='hf_model'?get('mixRewardModelId')||'not selected':get('mixPpoReward')],['Critic',k==='hf'?get('mixCriticHfRepo')||'not selected':k.toUpperCase()]];
 setText('mixSetupSummary',summary.map(x=>x[0]+' : '+x[1]).join('  ·  '));updateNewObjectiveQuick();}
function mixedPayload(){
 const pt=get('mixPtEnabled')==='on',sft=get('mixSftEnabled')==='on',ppo=get('mixPpoEnabled')==='on',pref=get('mixPrefEnabled')==='on';
 if(!pt&&!sft&&!ppo)throw Error('Enable PT, SFT or PPO');
 if(!sft&&!ppo){if(pref)throw Error('Preference-SFT requires SFT');return {enabled:false};}
 const data={enabled:true};
 if(pref&&!sft)throw Error('Preference-SFT requires SFT to be ON');
 for(const [field,id] of Object.entries(mixedIds)){
   const raw=get(id);data[field]=mixedNumeric.has(field)?Number(raw):raw;
   if(mixedNumeric.has(field)&&(!raw||!Number.isFinite(data[field])||(mixedInt.has(field)&&!Number.isInteger(data[field]))))throw Error('Invalid '+field);
 }
 data.ppo_adaptive_kl=get('mixPpoAdaptiveKl')==='on';
 data.distributed_critic=get('mixDistributedCritic')!=='off';
 data.critic_rollout_gossip=get('mixDistributedCritic')==='rollout';
 data.reward_model_idle_offload=get('mixRewardIdleOffload')==='on';
 if(data.rl_algorithm==='grpo'){data.critic_kind='mlp';data.critic_init='';data.distributed_critic=false;data.critic_rollout_gossip=false;data.critic_offpolicy='auto';data.ppo_adaptive_kl=false;data.ppo_reference_aux_coef=0;data.ppo_kl_coef=0;data.ppo_reuse=1;if(data.ppo_reward==='hf_model')throw Error('GRPO requires exact or token_match reward');}
 for(const [role,tag] of [['sft','Sft'],['ppo','Ppo']]){if(get('mix'+tag+'Source')==='hf')data[role+'_jsonl']='';else{for(const key of Object.keys(data))if(key.startsWith(role+'_hf_'))data[key]='';}}
 if(!pt)data.pt_weight=0;
 if(!sft){data.sft_weight=0;data.sft_jsonl='';for(const key of Object.keys(data))if(key.startsWith('sft_hf_'))data[key]=key.endsWith('_rejected_column')?'rejected':key.endsWith('_split')?ALL_HF_SPLITS:key.endsWith('_prompt_column')?'prompt':key.endsWith('_response_column')?'response':'';}
 if(!ppo&&!mixedPinnedPolicy)data.rl_algorithm='ppo';
 if(!ppo){data.ppo_weight=0;data.ppo_jsonl='';for(const key of Object.keys(data))if(key.startsWith('ppo_hf_'))data[key]=key.endsWith('_split')?ALL_HF_SPLITS:key.endsWith('_prompt_column')?'prompt':key.endsWith('_reference_column')?'reference':'';}
 if(pref){if(!(data.sft_pref_coef>0))data.sft_pref_coef=1;
   if(get('mixSftSource')==='hf'&&!data.sft_hf_rejected_column)throw Error('Preference-SFT requires a pinned rejected column');}
 else data.sft_pref_coef=0;
 if(sft&&!data.sft_jsonl&&!data.sft_hf_repo)throw Error('SFT ON requires a dataset (HF or local JSONL)');
 if(ppo&&!data.ppo_jsonl&&!data.ppo_hf_repo)throw Error('PPO ON requires a dataset (HF or local JSONL)');
 if(!data.sft_jsonl&&!data.ppo_jsonl&&!data.sft_hf_repo&&!data.ppo_hf_repo&&data.pt_weight<=0)throw Error('Select an SFT/PPO dataset or assign a positive PT weight');
 if(!mixedPinnedPolicy){
   if(!data.sft_jsonl&&!data.sft_hf_repo)data.sft_weight=0;
   if(!data.ppo_jsonl&&!data.ppo_hf_repo)data.ppo_weight=0;
 }
 if(get('task')!=='causal-lm')throw Error('Mixed PT/SFT/PPO currently requires causal-lm');
 return data;
}
function applyMixed(data){$('mixEnabled').value=data?.enabled?'on':'off';
 $('mixPtEnabled').value=data?.enabled&&Number(data.pt_weight)===0?'off':'on';
 $('mixSftEnabled').value=data?.enabled&&(data.sft_hf_repo||data.sft_jsonl)&&Number(data.sft_weight)!==0?'on':'off';
 $('mixPpoEnabled').value=data?.enabled&&(data.ppo_hf_repo||data.ppo_jsonl)&&Number(data.ppo_weight)!==0?'on':'off';
 $('mixPrefEnabled').value=data?.enabled&&Number(data.sft_pref_coef)>0?'on':'off';for(const [field,id] of Object.entries(mixedIds)){
  const value=data?.[field];const defaults={rl_algorithm:'ppo',grpo_group_size:4,pt_weight:1,sft_weight:1,ppo_weight:.2,ppo_clip:.2,
    mixed_actor_grad_norm:0,ppo_kl_coef:.02,ppo_value_coef:.5,ppo_gamma:.99,ppo_gae_lambda:.95,ppo_adv_norm:'legacy',ppo_target_kl:0,ppo_kl_horizon:128,ppo_entropy_coef:0,ppo_critic_grad_norm:0,ppo_reference_aux_coef:0,sft_label_smoothing:0,sft_hf_rejected_column:'rejected',sft_pref_coef:0,sft_pref_beta:2,sft_pref_margin:0,
    ppo_max_tokens:8,ppo_reuse:2,ppo_reward:'token_match',critic_offpolicy:'auto',
    reward_model_id:'',reward_model_revision:'',reward_model_device:'cpu',reward_model_loader:'sequence_classification',
    reward_model_output:'logits',reward_model_format:'plain',reward_model_index:0,reward_model_scale:1,reward_model_max_length:512,critic_kind:'mlp',critic_hidden:32,critic_lr:.001,critic_hf_repo:'',critic_hf_revision:'',critic_hf_loader:'sequence_classification',critic_hf_device:'cpu',critic_hf_max_length:512,critic_hf_head_init:'new'};
  const hfDefaults={sft_hf_split:ALL_HF_SPLITS,sft_hf_prompt_column:'prompt',sft_hf_response_column:'response',sft_hf_rejected_column:'rejected',ppo_hf_split:ALL_HF_SPLITS,ppo_hf_prompt_column:'prompt',ppo_hf_reference_column:'reference'};
  $(id).value=value??defaults[field]??hfDefaults[field]??'';
 }
 for(const tag of ['Sft','Ppo']){mixedSplitVariants[tag]=null;updateMixedSplitOptions(tag);}
 $('mixPpoAdaptiveKl').value=data?.ppo_adaptive_kl?'on':'off';$('mixDistributedCritic').value=data?.critic_rollout_gossip?'rollout':data?.distributed_critic?'on':'off';$('mixRewardIdleOffload').value=data?.reward_model_idle_offload?'on':'off';for(const [role,tag] of [['sft','Sft'],['ppo','Ppo']]){$('mix'+tag+'Source').value=data?.[role+'_hf_repo']?'hf':data?.[role+'_jsonl']?'local':'hf';}syncMixed();}
async function reloadMixed(room){
 roomDatasetValidated=null;
 const data=await api('mixedSettings',{room});mixedPinnedPolicy=data.pinned_policy||null;
 if(data.room_reinit_every!==undefined){$('trainReinitEvery').value=String(data.room_reinit_every);$('trainReinitEvery').readOnly=true;setText('trainAutoRefresh',data.room_reinit_every===0?'OFF':data.room_reinit_every+' publishes');}
 else {$('trainReinitEvery').readOnly=false;}
 // A fresh participant inherits the exact immutable HF references. Their
 // availability is checked again by the worker; no arbitrary local path is
 // sent over the signaling service.

 if(mixedPinnedPolicy&&!data.enabled){
   data.enabled=true;
   const p=mixedPinnedPolicy;
   if(Array.isArray(p.weights)&&p.weights.length===3){
     [data.pt_weight,data.sft_weight,data.ppo_weight]=p.weights;
   }
   for(const key of ['ppo_clip','ppo_kl_coef','ppo_value_coef','ppo_gamma',
                     'ppo_gae_lambda','ppo_max_tokens','ppo_reuse','ppo_reward']){
     if(p[key]!==undefined)data[key]=p[key];
   }
   if(p.grpo_v15064){data.rl_algorithm='grpo';data.grpo_group_size=p.grpo_v15064.group_size;}
   if(p.ppo_stability_v99)Object.assign(data,p.ppo_stability_v99);
   if(p.sft_ref_free_preference_v99)Object.assign(data,p.sft_ref_free_preference_v99);
   if(p.mixed_actor_grad_norm_v99!==undefined)data.mixed_actor_grad_norm=p.mixed_actor_grad_norm_v99;
   if(p.reward_model){data.reward_model_id=p.reward_model.repo;data.reward_model_revision=p.reward_model.revision;
     data.reward_model_output=p.reward_model.output;data.reward_model_loader=p.reward_model.loader;data.reward_model_format=p.reward_model.format;data.reward_model_index=p.reward_model.index;
     data.reward_model_scale=p.reward_model.scale;data.reward_model_max_length=p.reward_model.max_length;
     data.reward_model_device='cpu';}
   data.distributed_critic=['signed-root-critic-gossip-v78','checkpoint-verified-trajectory-is-v81'].includes(p.critic_distribution);
   data.critic_rollout_gossip=p.critic_distribution==='checkpoint-verified-trajectory-is-v81';
   data.critic_offpolicy=p.critic_offpolicy==='unclipped-trajectory-is-mc-v79'?'trajectory_is':'gae';
   if(p.critic){data.critic_kind=p.critic.kind;data.critic_hidden=p.critic.hidden;data.critic_lr=p.critic.lr; if(p.critic.hf){data.critic_hf_repo=p.critic.hf.repo;data.critic_hf_revision=p.critic.hf.revision;data.critic_hf_loader=p.critic.hf.loader;data.critic_hf_max_length=p.critic.hf.max_length;data.critic_hf_head_init=p.critic.hf.head_init?'new':'pretrained';data.critic_hf_device='cpu';}}
 }
 applyMixed(data);
 // Shared datasets are edited in the private TRAINING dialog. No silent fallback.
 if(data.room_training)setText('mixSetupSummary','ルームの固定ポリシー · 個別データセットはTRAININGで変更できます');
}
for(const [role,tag] of [['sft','Sft'],['ppo','Ppo']]){
 $('mix'+tag+'HfSplitChoice').addEventListener('change',()=>{$('mix'+tag+'HfSplit').value=get('mix'+tag+'HfSplitChoice');});
 $('mix'+tag+'HfSplit').addEventListener('input',()=>{const chosen=get('mix'+tag+'HfSplit');const choice=$('mix'+tag+'HfSplitChoice');if([...choice.options].some(o=>o.value===chosen))choice.value=chosen;});
 $('mix'+tag+'HfConfig').addEventListener('input',updateMixedSplitOptions.bind(null,tag));
 for(const field of ['HfRepo','HfRevision'])$('mix'+tag+field).addEventListener('input',()=>{mixedSplitVariants[tag]=null;updateMixedSplitOptions(tag);});
 $('mix'+tag+'Source').addEventListener('change',syncMixed);
 $('mix'+tag+'HfSearch').addEventListener('click',safe(role.toUpperCase()+' Hub',()=>openHubPicker(role,$('mix'+tag+'HfSearch'))));
 $('mix'+tag+'HfProbe').addEventListener('click',safe('Validate '+role.toUpperCase()+' schema',async()=>{
   const params={role,repo:get('mix'+tag+'HfRepo'),revision:get('mix'+tag+'HfRevision'),
     config:get('mix'+tag+'HfConfig'),split:get('mix'+tag+'HfSplit')||ALL_HF_SPLITS,
     prompt_column:get('mix'+tag+'HfPrompt'),reward:get('mixPpoReward')};
   params[role==='sft'?'response_column':'reference_column']=get('mix'+tag+'HfOther');
   setText('mix'+tag+'HfStatus','Validating first streamed row…');
   const result=await api('mixProbeDataset',params);
   if(result.mode==='columns'){
     $('mix'+tag+'HfPrompt').value=result.prompt_column;
     $('mix'+tag+'HfOther').value=result[role==='sft'?'response_column':'reference_column'];
   }
   setText('mix'+tag+'HfStatus','Verified: '+result.columns.join(', ')+'. Mapping: '+
     (result.mode==='messages'?'messages -> chat prompt + assistant answer':
       result.prompt_column+' / '+result[role==='sft'?'response_column':'reference_column']));
   notify(role.toUpperCase()+' dataset mapping verified');
 }));
 $('mix'+tag+'HfResults').addEventListener('change',()=>{
   const select=$('mix'+tag+'HfResults'),opt=select.selectedOptions[0];if(!select.value)return;
   $('mix'+tag+'HfRepo').value=select.value;
   if(/^[a-fA-F0-9]{40}$/.test(opt.dataset.sha||''))$('mix'+tag+'HfRevision').value=opt.dataset.sha;
 });
 $('mix'+tag+'HfInspect').addEventListener('click',safe('Inspect '+role.toUpperCase()+' dataset',async()=>{
   const repo=get('mix'+tag+'HfRepo');const revision=get('mix'+tag+'HfRevision');
   const info=await api('mixPinDataset',{repo});
   $('mix'+tag+'HfRevision').value=info.revision;const variants=info.variants||[];
   mixedSplitVariants[tag]=variants;
   if([...new Set(variants.map(v=>v.config))].length===1)$('mix'+tag+'HfConfig').value=variants[0].config;
 $('mix'+tag+'HfSplit').value=ALL_HF_SPLITS;
   updateMixedSplitOptions(tag);
   setText('mix'+tag+'HfStatus',variants.length?('既定は全Split。候補: '+variants.slice(0,12).map(x=>x.config+'/'+x.split).join(', ')):(info.metadata_warning||'候補がないため、全Splitまたは手入力で指定してください。'));
 }));
}
$('mixEnabled').addEventListener('change',syncMixed);
$('mixRlAlgorithm').addEventListener('change',()=>{if(get('mixRlAlgorithm')==='grpo'){$('mixPpoKl').value='0';$('mixPpoReuse').value='1';$('mixPpoAdaptiveKl').value='off';$('mixPpoReferenceAux').value='0';if(get('mixPpoReward')==='hf_model')$('mixPpoReward').value='token_match';}syncMixed();});
$('mixCriticKind').addEventListener('change',syncMixed);
$('mixDistributedCritic').addEventListener('change',syncMixed);
$('mixCriticSearch').addEventListener('click',safe('HF Critic Hub',()=>openHubPicker('critic',$('mixCriticSearch'))));
$('mixCriticSearchResults').addEventListener('change',()=>{
 const sel=$('mixCriticSearchResults');if(!sel.value)return;
 $('mixCriticHfRepo').value=sel.value;const sha=sel.selectedOptions[0]?.dataset.sha||'';
 if(/^[a-fA-F0-9]{40}$/.test(sha))$('mixCriticHfRevision').value=sha;
});
$('mixCriticPin').addEventListener('click',safe('Value Critic revision',async()=>{
 const found=await api('rewardInspect',{repo:get('mixCriticHfRepo')});
 $('mixCriticHfRevision').value=found.revision;
 notify('Pinned Critic '+found.id+' @ '+found.revision.slice(0,12));
}));

$('mixPpoReward').addEventListener('change',syncMixed);
$('mixRewardSearch').addEventListener('click',safe('HF Reward Hub',()=>openHubPicker('reward',$('mixRewardSearch'))));
$('mixRewardSearchResults').addEventListener('change',()=>{
  const select=$('mixRewardSearchResults');const opt=select.selectedOptions[0];
  if(!select.value)return;
  $('mixRewardModelId').value=select.value;
  if(opt.dataset.sha)$('mixRewardRevision').value=opt.dataset.sha;
});
$('mixRewardPin').addEventListener('click',safe('Reward Model revision',async()=>{
  const found=await api('rewardInspect',{repo:get('mixRewardModelId')});
  $('mixRewardRevision').value=found.revision;
  notify('Pinned '+found.id+' @ '+found.revision.slice(0,12));
}));

for(const [button,target,kind] of [['pickMixSft','mixSftPath','sft'],['pickMixPpo','mixPpoPath','ppo'],['pickMixCritic','mixCriticInit','critic']]){
 $(button).addEventListener('click',safe('Browse',async()=>{const r=await api('pickMixFile',{kind});if(r.path)$(target).value=r.path;}));
}
function selectedPublishSteps(plan){
 const mode=get('trainPublishMode');
 if(mode==='adaptive')return plan?.legacy_local_steps||4;
 if(mode==='wan')return plan?.local_steps||32; // worker may increase cadence after observing signed patch bytes
 const n=Number(get('trainLocalSteps'));
 if(!Number.isInteger(n)||n<4||n>1024||n%4!==0)throw Error('Publication interval must be a multiple of 4, 4..1024 minibatches');
 return n;
}
function updatePublishControls(){
 const mode=get('trainPublishMode');if(mode==='wan')$('trainLocalSteps').value=String(autoPlan?.local_steps||32);$('trainLocalSteps').disabled=mode!=='custom';
 if(!run.running&&autoPlan){try{setText('trainAutoPublish',selectedPublishSteps(autoPlan)+' / publish');}catch(_){setText('trainAutoPublish','—');}}
}
$('trainPublishMode').addEventListener('change',updatePublishControls);
$('trainLocalSteps').addEventListener('change',updatePublishControls);
function updatePeerPtStatus(){setText('peerPtStatus',get('peerPtMode')==='custom'
  ?('独自PT: '+peerPtSources.length+' source(s) · この端末専用'):'PT: ルームの既定データセット');}
$('peerPtMode').addEventListener('change',updatePeerPtStatus);
$('peerPtUseDraft').addEventListener('click',()=>{
  const list=sourcePayload();
  if(!list.length){notify('DATASETSでPTデータセットを追加してください',true);return;}
  peerPtSources=list;
  $('peerPtMode').value='custom';updatePeerPtStatus();
  notify('選択した '+list.length+' 個のデータセットをこのピアのPTに使用します（学習開始時に保存）');
});
async function loadPeerPtSettings(room){
  const response=await api('peerPtSettings',{room});
  if(get('room')!==room)return;
  peerPtSources=response.sources||[];
  $('peerPtMode').value=peerPtSources.length?'custom':'room';
  updatePeerPtStatus();
}
// Per-device preferences only; never modify the signed shared room manifest.
function trainingPrefsPayload(){return {publish_mode:get('trainPublishMode'),
 local_steps:Number(get('trainLocalSteps')),snapshot_priority:get('trainSnapshotPriority'),
 bandit_wire_cost:Number(get('trainBanditWireCost')),
 partial_loha_fraction:Number(get('trainPartialLohaFraction')),
 staleness_half_life_events:Number(get('trainStalenessHalfLife')),
 diloco_inner_steps:Number(get('trainDilocoInnerSteps')),
 turn_transport:get('trainTurnTransport'),relay_only:get('trainRelayOnly')==='on',
 resource_cpu_threads:Number(get('trainResourceCpuThreads')),
 resource_max_memory_gib:Number(get('trainResourceRamGib')),
 resource_gpu_fraction:Number(get('trainResourceGpuFraction')),
 resource_train_minutes:0,
 max_global_delta_rms:Number(get('trainMaxGlobalDeltaRms'))};}
async function persistTrainingPrefs(){
 const payload=trainingPrefsPayload();
 // The backend also checks this exact schema. Invalid partial input is not saved.
 if(!Number.isInteger(payload.local_steps)||payload.local_steps<4||payload.local_steps>1024||payload.local_steps%4)return;
 if(!Number.isFinite(payload.bandit_wire_cost)||payload.bandit_wire_cost<0||payload.bandit_wire_cost>10)return;
 if(!Number.isFinite(payload.partial_loha_fraction)||payload.partial_loha_fraction<=0||payload.partial_loha_fraction>1)return;
 if(!Number.isFinite(payload.staleness_half_life_events)||payload.staleness_half_life_events<0||payload.staleness_half_life_events>100000)return;
 if(!Number.isInteger(payload.diloco_inner_steps)||payload.diloco_inner_steps<0||payload.diloco_inner_steps>8192)return;
 await api('setTrainingPrefs',payload);
}
for(const id of ['trainPublishMode','trainLocalSteps','trainSnapshotPriority',
                 'trainTurnTransport','trainRelayOnly','trainBanditWireCost',
                 'trainPartialLohaFraction','trainStalenessHalfLife','trainDilocoInnerSteps',
                 'trainResourceCpuThreads','trainResourceRamGib',
                 'trainResourceGpuFraction',
                 'trainMaxGlobalDeltaRms']){
 $(id).addEventListener('change',()=>{void persistTrainingPrefs().catch(e=>notify('Training preferences: '+String(e.message||e),true));});
}
function trainingOptions(plan){
 if(!plan||!plan.can_train)throw Error('This device cannot train the pinned shared rank; relay-only participation is supported when a suitable peer worker is online.');
 if(!Number.isInteger(plan.max_length)||!Number.isInteger(plan.local_steps))throw Error('Automatic training policy not available');
 const steps=selectedPublishSteps(plan),manual=get('trainPublishMode')!=='adaptive';
 const wireCost=Number(get('trainBanditWireCost'));
 if(!Number.isFinite(wireCost)||wireCost<0||wireCost>10)throw Error('WAN bandit communication cost must be in [0,10]');
 if(get('peerPtMode')==='custom'&&!peerPtSources.length)throw Error('Select independent PT datasets using DATASETS → Apply to this peer');
 return {auto_model_cadence:get('trainPublishMode')==='wan',bandit_wire_cost:Number(get('trainBanditWireCost')),partial_loha_fraction:Number(get('trainPartialLohaFraction')),staleness_half_life_events:Number(get('trainStalenessHalfLife')),diloco_inner_steps:Number(get('trainDilocoInnerSteps')),peer_pt_sources:get('peerPtMode')==='custom'?peerPtSources:[],room:get('room'),base:get('base'),ws:get('ws'),kind:plan.kind,rank:plan.rank,reinit_every:Number(get('trainReinitEvery')),room_public:get('visibility')==='public',optimizer:get('trainOptimizer'),initialization:(get('creationMode')==='weights'?get('modelInitialization'):'config'),lr:Number(get('trainLr')),local_steps:steps,min_publish_steps:manual?steps:0,snapshot_priority:get('trainSnapshotPriority'),turn_transport:get('trainTurnTransport'),relay_only:get('trainRelayOnly')==='on',shard_mb:1,max_length:plan.max_length,streaming_base:get('trainStreamingBase')==='on',disk_cache_fraction:Number(get('trainDiskCacheFraction')),wide_lora_rank:plan.wide_lora_rank,rounds:0,push_fanout:Number(get('trainPushFanout')),journal_sync:get('trainJournalSync'),max_journal_gb:Number(get('trainJournalMaxGb')),compute_device:get('trainComputeDevice'),
 resource_cpu_threads:Number(get('trainResourceCpuThreads')),
 resource_max_memory_gib:Number(get('trainResourceRamGib')),
 resource_gpu_fraction:Number(get('trainResourceGpuFraction')),
 resource_train_minutes:0,
 max_global_delta_rms:Number(get('trainMaxGlobalDeltaRms')),
 use_peer_datasets:true,mixed_training:privateMixedPayload()};
}
async function refreshAutoPlan(requireFresh=false){
  const sequence=++autoPlanRequest;
  const payload={room:get('room'),model:get('model'),revision:get('revision'),kind:get('kind')};
  const plan=await api('plan',payload);
  // A background plan can finish after the user selects a different model.
  // Never let it override a newer model's parameters or launch settings.
  if(sequence!==autoPlanRequest||payload.room!==get('room')||
     payload.model!==get('model')||payload.revision!==get('revision')||
     payload.kind!==get('kind')){
    if(requireFresh)throw Error('Model changed during training preparation; retry Start');
    return autoPlan||plan;
  }
  autoPlan=plan;
  updatePublishControls();
  setText('trainAutoRank',String(plan.local_physical_rank_estimate||plan.rank)+' est. physical / '+plan.rank+' max'+(plan.can_train?'':' · relay only'));
  setText('trainAutoContext',plan.max_length+' tokens (maximum)');
  setText('trainAutoRefresh',Number(get('trainReinitEvery'))===0?'OFF':get('trainReinitEvery')+' publishes');
  if(!run.running)setText('trainAutoPublish',selectedPublishSteps(plan)+' / publish');
  if(!run.running)setText('trainAutoPeers','Automatic (live)');
  setText('trainAutoNote',t('autoNote')+' '+(plan.memory_warning?'【注意】rank 8がメモリ推定を超えています。通信間隔の延長はVRAM削減にはなりません。文脈長・オフロード・空きメモリを確認してください。 ':'')+(plan.estimated_parameters?('推定 '+(plan.estimated_parameters/1e9).toFixed(2)+'B parameters · '):'')+(plan.reason||''));
  return plan;
}
$('kind').addEventListener('change',()=>{void safe('Auto tuning',refreshAutoPlan)();});
// Test public HF dataset schemas without moving entire training files into GUI.
// A failure is a PT-only fallback for that role, never an invented dataset.
let roomDatasetCheck=null;
let roomDatasetCheckRoom=null;
let roomDatasetValidated=null;
async function autoResolveRoomObjectives(room){
 if(roomDatasetValidated===room)return;
 if(roomDatasetCheck && roomDatasetCheckRoom===room)return await roomDatasetCheck;
 if(!mixedPinnedPolicy||peerDataState?.room_mixed)return;
 roomDatasetCheckRoom=room;
 roomDatasetCheck=(async()=>{
   const roles=[['sft','Sft'],['ppo','Ppo']];
   const pending=roles.filter(([role,tag])=>get('mix'+tag+'Source')==='hf'&&get('mix'+tag+'HfRepo'));
   if(!pending.length){roomDatasetValidated=room;return;}
   const checks=await Promise.all(pending.map(async ([role,tag])=>{
      const params={role,repo:get('mix'+tag+'HfRepo'),revision:get('mix'+tag+'HfRevision'),
        config:get('mix'+tag+'HfConfig'),split:get('mix'+tag+'HfSplit')||ALL_HF_SPLITS,
        prompt_column:get('mix'+tag+'HfPrompt'),reward:get('mixPpoReward')};
      params[role==='sft'?'response_column':'reference_column']=get('mix'+tag+'HfOther');
      let timeout;
      try{return {role,tag,result:await Promise.race([
        api('mixProbeDataset',params),
        new Promise((_,reject)=>{timeout=setTimeout(()=>reject(Error('dataset preflight timeout')),8000);})
      ])};}catch(error){return {role,tag,error};}
      finally{if(timeout)clearTimeout(timeout);}
   }));
   if(get('room')!==room)return;
   const failed=checks.filter(x=>x.error);
   for(const x of failed){$('mix'+x.tag+'HfRepo').value='';setText('mix'+x.tag+'HfStatus',
      'PT fallback: '+String(x.error.message||x.error));}
   const any=get('mixSftHfRepo')||get('mixPpoHfRepo')||get('mixSftPath')||get('mixPpoPath');
   if(!any){$('mixEnabled').value='off';}
   syncMixed();roomDatasetValidated=room;
   if(failed.length)notify('Room objectives: '+failed.map(x=>x.role.toUpperCase()).join(', ')+' unavailable; PT remains active',true);
 })().finally(()=>{if(roomDatasetCheckRoom===room){roomDatasetCheck=null;roomDatasetCheckRoom=null;}});
 return await roomDatasetCheck;
}
let trainingLaunchPending=false;
async function startOrResume(){
  if(trainingLaunchPending)return;
  trainingLaunchPending=true;
  try{
  // A quick Start click during launch must wait for the saved-room selection
  // to finish. Never reinterpret an uninitialized new-room draft as a model.
  await boot();
  // The signed objectives are fixed by the room manifest. Verify only offered
  // datasets; unavailable ones fall back to PT without changing its signature.

  // Selecting a different card is never a request to keep training the
  // previous model. Explicit Start applies that card, even if another room
  // was activated earlier in this WebView.
  if(selectedByUser&&selected?.local&&selected.room_id!==activatedRoom)await selectModel();
  // A Start click for the SAME running room is idempotent. A Start click for
  // another room requests an explicit, graceful handoff below instead.
  if(run.running&&run.model_id===activatedRoom){
    if(run.relay_only){await api('resume');notify(t('trainResumed')+' · データセット変更は切断後の新規起動で反映');}
    else notify(t('alreadyTraining'));
    await poll();return;
  }
  // Check the room *before* validating training-objective inputs. Otherwise
  // a fresh GUI reports misleading PT/SFT errors instead of "no saved model".
  if(!activatedRoom)throw Error(lang==='ja'?'再開できる保存済みモデルがありません。MODELSで学習するモデルを選択するか、NEW MODELで作成してください。':'No saved training model to resume. Select an existing model in MODELS or create one in NEW MODEL.');
  const payload=settingsPayload(true);
  if(activatedRoom!==payload.room)throw Error(lang==='ja'?'学習ルームの選択が変わりました。MODELSで対象モデルを再選択してください。':'Training room changed. Re-select the intended saved model in MODELS.');
  if(selected&&selected.room_id===payload.room&&['unavailable','unsupported'].includes(selected.compatibility?.status))throw Error(t('cannotTrain')+': '+selected.compatibility.reason);
  const listing=await api('localModels');
  if(!(listing.models||[]).some(x=>x.room_id===payload.room))throw Error('Model is not saved locally. Select or create the model first.');
  const old=(await api('select',{room:payload.room,ws:payload.ws})).manifest;
  const same=old.model.id===payload.model&&old.model.revision===payload.revision&&old.model.architecture===payload.task&&old.datasets.seed===payload.seed&&JSON.stringify(old.datasets.sources)===JSON.stringify(payload.sources);
  if(!same)throw Error('Model is immutable. Re-select it in MODELS before starting.');
  await autoResolveRoomObjectives(payload.room);
  const plan=await refreshAutoPlan(true);
  if(get('room')!==payload.room||get('model')!==payload.model||get('revision')!==payload.revision)
    throw Error('Room changed during training preparation; retry Start');
  const options=trainingOptions(plan);
  // Validate Hub split metadata and disk space BEFORE downloading the large
  // Qwen model or allocating a GPU trainer. Keep the signed manifest immutable.
  const preflight=await api('preflightTrain',{room:payload.room,peer_pt_sources:options.peer_pt_sources||[]});
  if(preflight.warnings?.length)notify('開始前の注意: '+preflight.warnings.join(' / '));
  // Backend serializes stop(wait=True) + new launch under the same RLock.
  // Never force-kill an old trainer or start two room journals in parallel.
  const changing=run.running&&run.model_id!==payload.room;
  const out=changing
    ?await api('switch',{...options,expected_active_room:run.model_id})
    :await api('start',options);
  notify(t('trainStarted')+' · PID '+out.pid);
  historyVersion++;historyModel=payload.room;chartTelemetry=[];chartHistoryAxis='steps';lastHistoryFetch=0;
  await poll();
  if(currentTab==='training')void refreshChartHistory(true).catch(()=>{});
  }finally{trainingLaunchPending=false;}
}
async function pause(){const r=await api('pause');if(r.running)notify(t('trainPaused'));else notify(t('idle'));await poll();}
async function disconnect(){await api('disconnect');notify(t('disconnecting'));await poll();}
$('start').addEventListener('click',safe('Training',startOrResume));$('stop').addEventListener('click',safe('Pause',pause));$('disconnect').addEventListener('click',safe('Disconnect',disconnect));$('dockToggle').addEventListener('click',safe('Training',async()=>run.running&&!run.relay_only?pause():startOrResume()));$('dockTraining').addEventListener('click',()=>navigate('training'));
$('trainOptimizer').addEventListener('change',()=>{if(get('trainOptimizer')==='lora-muon')$('kind').value='lora';});
for(const [id,kind] of [['openCheckpoints','checkpoints'],['openModels','models'],['openGenesis','genesis']])$(id).addEventListener('click',safe('Files',async()=>{if(!get('room'))throw Error(t('needSelect'));const r=await api('open',{room:get('room'),kind});setText('storageStatus',r.path);notify(r.path);}));
$('copyLogs').addEventListener('click',safe('Logs',async()=>{const r=await api('copy');notify(r.chars+' characters copied');}));
$('saveLogs').addEventListener('click',safe('Logs',async()=>{const r=await api('saveLog');notify(r.path);}));
$('captureSnapshot').addEventListener('click',safe('Snapshot',async()=>{const r=await api('captureSnapshot',{room:get('room')});setText('evalCheckpoint','SAVE REQUEST QUEUED…');notify(r.message||'Snapshot requested');await updateCheckpoints();}));
const evalChat={room:null,history:[],pending:null,error:''};
let queuedEval=null,queuedEvalIdleTicks=0,evalRevision=0,evalSubmitting=false;
function ensureChatRoom(){
 const room=get('room');
 if(evalChat.room!==room){evalRevision++;evalChat.room=room;evalChat.history=[];evalChat.pending=null;evalChat.error='';}
}
function isChatMode(){return get('evalMode')==='chat';}
function renderEvalChat(){
 ensureChatRoom();
 const chat=isChatMode();
 $('evalChatTranscript').hidden=!chat;
 $('evalMode').closest('.eval-config').classList.toggle('chat-mode',chat);
 $('evalChatSystemPanel').hidden=!chat;
 $('clearEvalChat').hidden=!chat;
 $('evalPromptLabel').textContent=chat?'メッセージ':'プロンプト';
 $('runEval').textContent=chat?'▶ 送信':t('generate');
 $('evalPrompt').placeholder=chat?'メッセージを入力（送信でモデルが応答します）':'Once upon a time...';
 $('evalChatSystem').disabled=!!evalChat.history.length;
 $('clearEvalChat').disabled=!!evalChat.pending;
 $('runEval').disabled=!!evalChat.pending||evalSubmitting;
 $('cancelEval').disabled=evalSubmitting;
 const log=$('evalChatTranscript');if(!chat)return;
 log.replaceChildren();
 const pending=evalChat.pending;
 const turns=[...evalChat.history];
 if(pending){turns.push({role:'user',content:pending.user,pending:true});turns.push({role:'assistant',content:pending.status||'応答を準備中…',pending:true});}
 if(!turns.length)log.append(create('div','eval-chat-hint','モデルを選んでメッセージを送信してください。チャット非対応のモデルでは文章補完としてテストします。'));
 for(const msg of turns){
   const item=create('div','eval-chat-turn '+msg.role+(msg.pending?' pending':''));
   item.append(create('span','eval-chat-role',msg.role==='user'?'YOU':'KCIA'));
   item.append(document.createTextNode(msg.content));
   log.append(item);
 }
 if(evalChat.error)log.append(create('div','eval-chat-error',evalChat.error));
 log.scrollTop=log.scrollHeight;
}
function prepareChatMessages(content){
 const system=$('evalChatSystem').value.trim();
 let history=evalChat.history.slice();
 const user={role:'user',content};
 // Only complete user/assistant pairs are retained. Remove older turns until
 // both character and message-count safety limits fit the backend contract.
 let messages=()=>[...(system?[{role:'system',content:system}]:[]),...history,user];
 while(history.length && (messages().length>24||messages().reduce((n,m)=>n+m.content.length,0)>8000))history=history.slice(2);
 const result=messages();
 if(result.length>24||result.reduce((n,m)=>n+m.content.length,0)>8000)
   throw Error('会話が長すぎます。メッセージを短くするか会話を消去してください。');
 return result;
}
$('evalMode').addEventListener('change',()=>{renderEvalChat();});
renderEvalChat();
$('evalPrompt').addEventListener('keydown',event=>{
 if(isChatMode()&&event.key==='Enter'&&!event.shiftKey&&!event.isComposing){
   event.preventDefault();$('runEval').click();
 }
});
$('clearEvalChat').addEventListener('click',()=>{
 if(evalChat.pending)return;
 evalChat.history=[];evalChat.error='';$('evalChatSystem').disabled=false;renderEvalChat();
 setText('evalStatus','IDLE');
});
$('runEval').addEventListener('click',safe('EVAL',async()=>{
 if(!get('room'))throw Error(t('needSelect'));
 ensureChatRoom();
 if(evalChat.pending||evalSubmitting)throw Error('推論処理が完了するまでお待ちください。');
 evalChat.error='';
 const chat=isChatMode();
 const prompt=$('evalPrompt').value;
 const options={room:get('room'),scope:get('evalScope'),prompt:chat?'':prompt,precision:get('evalPrecision'),max_tokens:Number(get('evalMaxTokens'))};
 if(chat){
   if(!prompt.trim())throw Error('メッセージを入力してください。');
   if(prompt.length>4000)throw Error('チャットメッセージは4000文字以内です。');
   options.messages=prepareChatMessages(prompt.trim());
   evalChat.pending={room:options.room,user:prompt.trim()};
   renderEvalChat();
 }
 const revision=++evalRevision;evalSubmitting=true;renderEvalChat();
 let r;try{r=await api('eval',options);}catch(e){
   if(revision!==evalRevision) return;
   evalChat.pending=null;evalChat.error=String(e?.message||e);renderEvalChat();setText('evalStatus','ERROR');setText('evalResult','EVAL: '+String(e?.message||e));throw e;
 }finally{evalSubmitting=false;renderEvalChat();}
 if(revision!==evalRevision)return;
 if(chat)$('evalPrompt').value='';
 if(r.pending_snapshot){queuedEval=options;queuedEvalIdleTicks=0;setText('evalStatus','SAVING');setText('evalResult','学習済み重みのスナップショットを保存しています…');setText('evalMeta','KCIA trained weights');return;}
 queuedEval=null;setText('evalStatus','RUNNING');setText('evalResult',t('evalRunning'));setText('evalMeta',r.scope);if(r.live)setText('evalResult','学習中のモデルで推論しています（重み保存なし）…');await pollEval();
}));
$('cancelEval').addEventListener('click',safe('Cancel',async()=>{evalRevision++;queuedEval=null;evalChat.pending=null;evalChat.error='';renderEvalChat();const response=await api('cancelEval');setText('evalStatus',response.busy?'WAITING':'CANCELLING');await pollEval();}));
async function pollEval(){
 ensureChatRoom();
 if(evalSubmitting)return;
 const revision=evalRevision;
 if(queuedEval){
   if(get('room')!==queuedEval.room){
     queuedEval=null;evalChat.pending=null;evalChat.error='保存中にモデルが切り替わりました。対象モデルに戻って再実行してください。';
     renderEvalChat();setText('evalStatus','CANCELLED');return;
   }
   const status=await api('snapshotStatus',{room:queuedEval.room});
   if(revision!==evalRevision||evalSubmitting)return;
   if(status.state==='idle'){
     if(++queuedEvalIdleTicks<3){setText('evalStatus','SAVING');return;}
     queuedEval=null;evalChat.pending=null;evalChat.error='保存要求の状態を確認できません。学習が停止・切替されていないか確認してください。';
     renderEvalChat();setText('evalStatus','SAVE ERROR');setText('evalResult',evalChat.error);return;
   }
   queuedEvalIdleTicks=0;
   if(status.state==='error'){
     setText('evalStatus','SAVE ERROR');setText('evalResult',status.error||'Snapshot export failed. See TRAINING logs.');queuedEval=null;
     evalChat.error=String(status.error||'スナップショット保存に失敗しました。');evalChat.pending=null;renderEvalChat();return;
   }
   if(status.state==='complete'){
     const payload=queuedEval;queuedEval=null;
     try{
       const next=await api('eval',payload);
       if(revision!==evalRevision||evalSubmitting)return;
       if(next.pending_snapshot){queuedEval=payload;return;}
     }catch(e){if(revision!==evalRevision||evalSubmitting)return;evalChat.error=String(e?.message||e);evalChat.pending=null;renderEvalChat();throw e;}
     setText('evalStatus','RUNNING');setText('evalResult',t('evalRunning'));
   }else{setText('evalStatus','SAVING');return;}
 }
 const state=await api('evalStatus');if(revision!==evalRevision||evalSubmitting||state.busy)return;if(state.room && state.room!==get('room'))return;if(state.running){
   if(state.live){
     const phase=state.phase||'queued';const elapsed=state.elapsed_seconds||0;
     setText('evalStatus',phase==='queued'?'WAITING':phase==='cancelling'?'CANCELLING':'RUNNING');
     const message=phase==='queued'?'学習処理の安全な区切りを待っています':phase==='cancelling'?'推論を安全に中断しています':phase==='generating'?'生成中 · '+(state.generated_tokens||0)+' tokens':'推論準備中（モデル処理・ロック待ち）';
     setText('evalResult',message+' · '+elapsed+'s（重み保存なし）');
     if(evalChat.pending){evalChat.pending.status=message+' · '+elapsed+'s';renderEvalChat();}
   }else{setText('evalStatus',state.retry==='cpu'?'RETRY CPU':'RUNNING');if(state.retry==='cpu')setText('evalResult','GPUメモリ不足のためCPUで安全に再試行しています…');}
   return;
 }if(!state.done)return;
 setText('evalStatus',state.exit_code===0&&!state.result?.error?(state.result?.partial?'PARTIAL':'DONE'):'ERROR');
 setText('evalResult',state.result?.text??(state.result?.error ? (state.result.error + (state.result.hint ? '\n\n'+state.result.hint : '')) : null)??state.logs??'—');
 setText('evalMeta',state.result?.error?String(state.logs||'').slice(-1800):(state.result?.scope??'')+(state.result?.precision?' · '+state.result.precision.toUpperCase():'')+(state.result?.device?' · '+state.result.device.toUpperCase():'')+(state.result?.chat_format==='plain-completion'?' · 文章補完形式':'')+(state.result?.checkpoint_fallback?' · 最新保存が破損しているため以前の検証済みチェックポイントを使用':'')+(state.cpu_retry?' · GPU OOM後にCPUで再試行':'')+(state.live&&state.result?.effective_max_tokens!=null?' · MAX TOKENS '+state.result.effective_max_tokens:'')+(state.live&&state.result?.kv_cache===true?' · KV CACHE ON':'')+(state.live&&state.result?.kv_cache_retried?' · KV CACHE FALLBACK':'')+(state.result?.partial?' · 時間上限までの生成結果':'') );
 if(evalChat.pending){
   if(state.exit_code!==0||state.result?.error)evalChat.error=(state.result?.error||state.logs||'推論に失敗しました。')+(state.result?.hint?'\n'+state.result.hint:'');
   if(state.exit_code===0&&!state.result?.error&&evalChat.room===evalChat.pending.room){
     evalChat.history.push({role:'user',content:evalChat.pending.user},
       {role:'assistant',content:(String(state.result?.text??'').trim()||'（空の応答）').slice(0,4000)});
     if(evalChat.history.length>22)evalChat.history=evalChat.history.slice(-22);
   }
   evalChat.pending=null;renderEvalChat();
 }
}
async function updateCheckpoints(){if(!get('room'))return;
 const room=get('room');const [info,progress]=await Promise.all([
   api('evalCheckpoints',{room}),api('snapshotStatus',{room}).catch(()=>({state:'idle'}))]);
 if(room!==get('room'))return; // response belongs to the old selection
 const cp=info.checkpoints?.[0];
 const checkpoint=cp?('SAVED CHECKPOINT #'+cp.seq+' · '+(cp.bytes/1073741824).toFixed(2)+' GiB · '+cp.tensors+' tensors'):'NO SAVED LEARNED WEIGHTS';
 const invalid=info.invalid?.[0];
 const broken=invalid?(' · 使用不可: '+invalid.file+' ('+invalid.reason+')'):'';
 const status=progress.state==='error'?'SAVE FAILED: '+(progress.error||'See TRAINING logs')+(cp?' · 以前の正常な保存あり':''):
              progress.state==='saving'?'SAVING WEIGHTS… '+checkpoint+(progress.warning?' · '+progress.warning:''):
              progress.state==='queued'?'SAVE REQUEST QUEUED… '+checkpoint:
              checkpoint+(progress.warning?' · '+progress.warning:'')+broken;
 setText('evalCheckpoint',status);
 // A failed manual export must not overwrite live inference status.
 if(progress.state==='error'&&!cp && queuedEval)setText('evalStatus','SAVE ERROR');
}
// Actual telemetry samples, not generated chart data or inferred validation metrics.
const NS='http://www.w3.org/2000/svg';
function svgEl(name,attrs={},txt){const n=document.createElementNS(NS,name);for(const [key,value] of Object.entries(attrs))n.setAttribute(key,String(value));if(txt!==undefined)n.textContent=String(txt);return n;}
function chartBounds(values,field){
  let lo=Math.min(...values),hi=Math.max(...values);
  const isAccuracy=['accuracy','pt_accuracy','sft_accuracy','sft_preference_accuracy','ppo_reference_match'].includes(field);
  // Top-1 now has an ADAPTIVE axis, still bounded by the mathematical range.
  // Avoid a zero-height range when all samples are identical.
  const minSpan=isAccuracy?0.08:Math.max(0.05,Math.abs(lo)*0.04,Math.abs(hi)*0.04);
  const delta=Math.max(hi-lo,minSpan);
  const padding=delta*0.09;
  let min=lo-padding,max=hi+padding;
  if(isAccuracy){
    min=Math.max(0,min);max=Math.min(1,max);
    if(max-min<minSpan){const center=(lo+hi)*0.5;
      min=Math.max(0,center-minSpan*0.5);
      max=Math.min(1,Math.max(min+minSpan,center+minSpan*0.5));
      min=Math.max(0,Math.min(min,max-minSpan));}
  }else{
    min=Math.min(min,lo);max=Math.max(max,hi);
    if(min>=max){min=lo-minSpan/2;max=hi+minSpan/2;}
    // Cross-entropy loss is non-negative, but do not conceal genuinely
    // negative values for alternative objectives.
    if(lo>=0)min=Math.max(0,min);
  }
  return {min,max};
}
function chartAxisNumber(value,field){
  return ['accuracy','pt_accuracy','sft_accuracy','sft_preference_accuracy','ppo_reference_match'].includes(field)?(value*100).toFixed(1)+'%':
      (Math.abs(value)>=100?value.toFixed(1):value.toFixed(Math.abs(value)<1?3:2));
}
function graphRoom(){return (selectedByUser&&selected?.local?selected.room_id:null)||activatedRoom||run.model_id||null;}
function currentRoomTelemetry(){
 // Old worker may still train while a different model has been selected.
 // Its live samples must never be merged into the new model's history.
 return !run.model_id||graphRoom()===run.model_id?latestTelemetry:[];
}
function chartPoints(field){
 const live=currentRoomTelemetry();
 const available=chartTelemetry.length?chartTelemetry:live;
 const period=Number(get('chartWindow'));
 const fresh=live.at(-1);
 const high=Number(chartHistoryAxis==='elapsed'&&chartTelemetry.length?chartTelemetry.at(-1)?.elapsed_s:fresh?.elapsed_s);
 // Enforce the selected time range even while appending the live tail.
 const cutoff=period&&Number.isFinite(high)?high-period:-Infinity;
 // Distinct local peer profiles have independent step counters. The server
 // combines them on a wall-time axis; never splice raw-profile steps into it.
 const combined=available.concat(chartHistoryAxis==='elapsed'&&chartTelemetry.length?[]:live.slice(-8));
 const unique=new Map();
 for(const s of combined){
  const x=Number(s?.steps),y=Number(s?.[field]),elapsed=Number(s?.elapsed_s);
  if(!Number.isFinite(x)||s?.[field]==null||!Number.isFinite(y))continue;
  if(period&&Number.isFinite(elapsed)&&elapsed<cutoff)continue;
  unique.set(x,{x,y});
 }
 const points=Array.from(unique.values()).sort((a,b)=>a.x-b.x);
 // Rendering >1,600 SVG path segments for each objective can freeze WebKit.
 // Evenly downsample only the DRAWN points, retaining original telemetry on disk.
 if(points.length>360){
   // Preserve local extrema instead of losing OOM/loss spikes to a simple
   // uniform redraw downsample. Keep both chronological endpoints.
   const sampled=[points[0]],bins=179;
   for(let b=0;b<bins;b++){
     const lo=1+Math.floor(b*(points.length-2)/bins);
     const hi=1+Math.floor((b+1)*(points.length-2)/bins);
     if(lo>=hi)continue;
     let low=lo,high=lo;
     for(let i=lo+1;i<hi;i++){
       if(points[i].y<points[low].y)low=i;
       if(points[i].y>points[high].y)high=i;
     }
     sampled.push(points[Math.min(low,high)]);
     if(low!==high)sampled.push(points[Math.max(low,high)]);
   }
   sampled.push(points[points.length-1]);
   return sampled;
 }
 return points;
}
function plot(id,field,precomputedPoints=null){
 const svg=$(id);svg.replaceChildren();
 const pts=precomputedPoints||chartPoints(field);
 if(!pts.length){svg.append(svgEl('text',{x:320,y:82,fill:'#91bfa5','text-anchor':'middle','font-size':13},field==='ppo_reference_match'?'NO LABELED REFERENCE (HF REWARD ≠ ACCURACY)':'NO MEASUREMENTS YET'));return;}
 const x0=pts[0].x,rawX1=pts[pts.length-1].x,x1=rawX1===x0?x0+1:rawX1;
 const {min:y0,max:y1}=chartBounds(pts.map(p=>p.y),field);
 const top=19,bottom=132,left=74,right=622;
 const xx=v=>left+(v-x0)/(x1-x0)*(right-left);
 const yy=v=>top+(y1-v)/(y1-y0)*(bottom-top);
 // Horizontal guide lines and accurate upper/lower Y-axis labels.
 for(let i=0;i<=4;i++){
  const y=top+(bottom-top)*i/4,val=y1-(y1-y0)*i/4;
  svg.append(svgEl('line',{x1:left,y1:y,x2:right,y2:y,stroke:i===4?'#426951':'#234435','stroke-width':i===4?1.1:.8,'stroke-dasharray':i===4?'':'3 5'}));
  svg.append(svgEl('text',{x:left-8,y:y+4,'text-anchor':'end',fill:'#b2d6bc','font-size':12},chartAxisNumber(val,field)));
 }
 for(let i=0;i<=4;i++){
  const x=left+(right-left)*i/4,val=x0+(x1-x0)*i/4;
  if(i>0&&i<4)svg.append(svgEl('line',{x1:x,y1:top,x2:x,y2:bottom,stroke:'#1d3629','stroke-dasharray':'2 7'}));
  svg.append(svgEl('text',{x,y:155,'text-anchor':i===0?'start':i===4?'end':'middle',fill:'#a7c4b0','font-size':11},Math.round(val).toLocaleString() ));
 }
 const coordinates=pts.map(p=>xx(p.x)+','+yy(p.y));
 const last=pts[pts.length-1];
 const poly='M'+coordinates.join(' L');
 const defs=svgEl('defs');const gradient=svgEl('linearGradient',{id:id+'-fill',x1:'0%',y1:'0%',x2:'0%',y2:'100%'});
 gradient.append(svgEl('stop',{offset:'0%','stop-color':'#10b981','stop-opacity':'.24'}),svgEl('stop',{offset:'100%','stop-color':'#10b981','stop-opacity':'0'}));defs.append(gradient);svg.append(defs);
 svg.append(svgEl('path',{d:poly+' L'+xx(last.x)+','+bottom+' L'+xx(pts[0].x)+','+bottom+' Z',fill:'url(#'+id+'-fill)'}));
 svg.append(svgEl('path',{d:poly,fill:'none',stroke:'#35e0a0','stroke-width':2.7,'stroke-linecap':'round','stroke-linejoin':'round'}));
 svg.append(svgEl('circle',{cx:xx(last.x),cy:yy(last.y),r:4.2,fill:'#e1ffeb',stroke:'#10b981','stroke-width':2}));
 // Hover/touch inspection shows actual raw data, never interpolated values.
 const inspectLine=svgEl('line',{x1:left,y1:top,x2:left,y2:bottom,stroke:'#c7f8da','stroke-dasharray':'4 4',visibility:'hidden'});
 const inspectDot=svgEl('circle',{cx:left,cy:top,r:4.5,fill:'#e8fff0',stroke:'#075b3d','stroke-width':1.5,visibility:'hidden'});
 const inspectText=svgEl('text',{x:right-4,y:top+13,'text-anchor':'end',fill:'#e4ffed','font-size':12,'font-weight':'600',visibility:'hidden'});
 svg.append(inspectLine,inspectDot,inspectText);
 const overlay=svgEl('rect',{x:left,y:top,width:right-left,height:bottom-top,fill:'transparent','pointer-events':'all'});
 function inspect(e){
   const rect=svg.getBoundingClientRect?.();
   if(!rect||!rect.width)return;
   const fraction=Math.min(1,Math.max(0,((e.clientX-rect.left)/rect.width*650-left)/(right-left)));
   const target=x0+fraction*(x1-x0);
   let lo=0,hi=pts.length-1;
   while(lo<hi){const mid=(lo+hi)>>1;if(pts[mid].x<target)lo=mid+1;else hi=mid;}
   const selected=lo>0&&Math.abs(pts[lo-1].x-target)<Math.abs(pts[lo].x-target)?pts[lo-1]:pts[lo];
   const px=xx(selected.x),py=yy(selected.y);
   for(const element of [inspectLine,inspectDot,inspectText])element.setAttribute('visibility','visible');
   inspectLine.setAttribute('x1',px);inspectLine.setAttribute('x2',px);
   inspectDot.setAttribute('cx',px);inspectDot.setAttribute('cy',py);
   inspectText.textContent=(chartHistoryAxis==='elapsed'?'TIME ':'STEP ')+Math.round(selected.x).toLocaleString()+(chartHistoryAxis==='elapsed'?'s':'')+'  •  '+chartAxisNumber(selected.y,field);
 }
 overlay.addEventListener('pointermove',inspect);
 overlay.addEventListener('pointerdown',inspect);
 overlay.addEventListener('pointerleave',()=>{for(const el of [inspectLine,inspectDot,inspectText])el.setAttribute('visibility','hidden');});
 svg.append(overlay);
}

const objectivePlots=[
 ['monitorLossPlot','loss','lossLatest'],
 ['monitorAccuracyPlot','accuracy','accuracyLatest'],
 ['monitorPtLossPlot','pt_loss','ptLossLatest'],
 ['monitorSftLossPlot','sft_loss','sftLossLatest'],
 ['monitorPpoActorLossPlot','ppo_actor_loss','ppoActorLossLatest'],
 ['monitorGrpoActorLossPlot','grpo_actor_loss','grpoActorLossLatest'],
 ['monitorPtAccuracyPlot','pt_accuracy','ptAccuracyLatest'],
 ['monitorSftAccuracyPlot','sft_accuracy','sftAccuracyLatest'],
 ['monitorSftPreferencePlot','sft_preference_accuracy','sftPreferenceLatest'],
 ['monitorPpoReferencePlot','ppo_reference_match','ppoReferenceLatest'],
 ['monitorPpoRewardPlot','ppo_reward','ppoRewardLatest'],
 ['monitorPpoKlPlot','ppo_kl','ppoKlLatest'],
 ['monitorPpoCriticLossPlot','ppo_critic_loss','ppoCriticLossLatest']
];
function renderObjectivePlots(){
 for(const [id,field,latestId] of objectivePlots){
   const svg=$(id);
   const rect=svg.getBoundingClientRect(), clip=$('chartsPanel').getBoundingClientRect();
   if(!rect.height||rect.top>clip.bottom+220||rect.bottom<clip.top-220)continue;
   const points=chartPoints(field);
   plot(id,field,points);
   const last=points.at(-1);
   setText(latestId,last?chartAxisNumber(last.y,field):'—');
 }
}
// Rebuilding nine full SVG plots on each status tick made macOS WebKit lag
// behind mouse events. Paint only when visible and at a bounded cadence.
let lastChartPaint=0,chartPaintTimer=null,lastChartSignature='';
function chartSignature(){
 // Cheap scalar signature avoids reconstructing nine SVG plots when network
 // status and latest training metrics have not changed. Explicit refreshes
 // (scroll, focus, history load) force a repaint regardless.
 const metrics=row=>row?[row.steps,row.elapsed_s,...objectivePlots.map(([,field])=>row[field])]:null;
 return JSON.stringify([graphRoom(),historyVersion,chartHistoryAxis,get('chartWindow'),get('chartFocus'),
  metrics(currentRoomTelemetry().at(-1)),chartTelemetry.length,metrics(chartTelemetry.at(-1))]);
}
function scheduleChartPaint(force=false){
 if(currentTab!=='training'||document.hidden)return;
 if(!force&&chartSignature()===lastChartSignature)return;
 if(chartPaintTimer!==null)return;
 const delay=force?0:Math.max(0,800-(Date.now()-lastChartPaint));
 chartPaintTimer=setTimeout(()=>{
   chartPaintTimer=null;
   if(currentTab!=='training'||document.hidden)return;
   requestAnimationFrame(()=>{
     if(currentTab!=='training'||document.hidden)return;
     const signature=chartSignature();
     if(!force&&signature===lastChartSignature)return;
     lastChartPaint=Date.now();lastChartSignature=signature;
     renderObjectivePlots();
   });
 },delay);
}
let scrollPaintTimer=null;
$('chartsPanel').addEventListener('scroll',()=>{
  // Scroll events can arrive dozens of times per second. Render newly visible
  // charts on a short, coalesced trailing edge instead of each wheel event.
  if(scrollPaintTimer!==null)return;
  scrollPaintTimer=setTimeout(()=>{scrollPaintTimer=null;scheduleChartPaint(true);},120);
},{passive:true});
let historyRefreshQueued=false;
async function refreshChartHistory(force=false){
  if(historyPending){if(force)historyRefreshQueued=true;return;}
  if(!force&&Date.now()-lastHistoryFetch<12000)return;
  const modelId=graphRoom();
  if(!modelId){chartTelemetry=[];return;}
  historyPending=true;lastHistoryFetch=Date.now();const version=historyVersion;
  try{
    const seconds=Number(get('chartWindow'));
    const result=await api('history',{room:modelId,window_seconds:seconds,max_points:seconds===0||seconds>=86400?1600:800});
    if(version===historyVersion&&modelId===graphRoom()&&result.model_id===modelId){
      chartTelemetry=Array.isArray(result.telemetry)?result.telemetry:[];
      chartHistoryAxis=result.history_axis==='elapsed'?'elapsed':'steps';
      lastHistoryFetch=Date.now();
      scheduleChartPaint(true);
    }
  }finally{historyPending=false;if(historyRefreshQueued){historyRefreshQueued=false;void refreshChartHistory(true).catch(()=>{});}}
}
$('chartFocus').addEventListener('change',()=>{
 const choice=get('chartFocus');
 for(const group of ['loss','accuracy','pt','sft','ppo'])$('chartsPanel').classList.toggle('focus-'+group,choice===group);
 scheduleChartPaint(true);
});
$('chartWindow').addEventListener('change',()=>{historyVersion++;lastHistoryFetch=0;/* retain the last good graph until its next history fetch succeeds */void safe('History',()=>refreshChartHistory(true))();drawRun();});
function drawRun(){const latest=(currentRoomTelemetry().at(-1)||chartTelemetry.at(-1));const active=run.running;const relay=active&&run.relay_only;const health=run.training_health||null;const label=active&&graphRoom()!==run.model_id?'前のモデル · '+(health?.label||t('training'))+' · Startで切替':health?.label||(relay?t('relay'):active?(run.stopping?t('stopping'):t('training')):t('idle'));
 setText('runStatus',label+(health?.reason?' · '+health.reason:'')+(active&&run.pid?' · PID '+run.pid:''));const loss=latest?.loss;const acc=latest?.accuracy;setText('monitorLoss',loss!=null?Number(loss).toFixed(3):'—');setText('monitorAccuracy',acc!=null?(100*Number(acc)).toFixed(1)+'%':'—');setText('monitorSpeed',latest?.steps_per_s!=null?Number(latest.steps_per_s).toFixed(2):'—');setText('monitorSteps',latest?.steps??0);if(latest?.publish_steps!=null)setText('trainAutoPublish',latest.publish_steps+' / publish');if(latest?.membership_count!=null)setText('trainAutoPeers',String(latest.membership_count)+' online');else if(latest?.channels!=null)setText('trainAutoPeers',String((latest.channels||0)+1)+'+ observed');if(active&&graphRoom()===run.model_id&&latest?.context_effective_tokens!=null){const initial=latest.context_configured_tokens??latest.context_effective_tokens, current=latest.context_effective_tokens, observed=latest.context_batch_tokens;setText('trainAutoContext','上限 '+initial+' → 実行 '+current+(observed!=null?' · batch '+observed:'')+' tokens');}setText('monitorUpdates',(latest?.emitted??0)+' / '+(latest?.inbound_applied??0)+' updates');setText('monitorQueue',latest?.inbox??'0');setText('monitorChannels',latest?.channels??'0');setText('lossLatest',loss!=null?Number(loss).toFixed(4):'—');setText('accuracyLatest',acc!=null?(Number(acc)*100).toFixed(2)+'%':'—');
 setText('dockModel',active?(models.find(x=>x.room_id===run.model_id)?.model||run.model_id||'KCIA'):'NO ACTIVE TRAINING');setText('dockState',label+(latest?.steps!=null?' · '+latest.steps+' steps':''));setText('dockLoss',loss!=null?'LOSS '+Number(loss).toFixed(4):'LOSS —');$('dockProgress').className='progress-fill'+(relay?' relay':active?' running':'');$('dockToggle').textContent=active&&!relay?t('pause'):t('start');
 setText('networkBadge',active?label.toUpperCase():'OFFLINE');setText('networkChannels',latest?.channels??0);setText('networkPush',latest?.push_mib!=null?latest.push_mib+' MiB':'—');setText('networkRepair',latest?.repair_mib!=null?latest.repair_mib+' MiB':'—');setText('networkDuplicates',latest?.inbound_duplicates??'—');setText('networkApplied',latest?.inbound_applied??'—');setText('networkInbox',latest?.inbox??'—');setText('networkLocalName',latest?.peer_id?short(latest.peer_id,25):'—');
 if(latest?.bandit_trials!==undefined){
   const n=Number(latest.bandit_trials)||0,g=latest.bandit_gain_per_1000;
   const cost=latest.bandit_signed_mib_per_step;
   setText('trainBanditStats','Bandit · '+n+' samples · loss trend/1000='+
     (g==null?'—':Number(g).toFixed(3))+' · estimated signed MiB/step='+
     (cost==null?'—':Number(cost).toFixed(2))+' · local-only proxy');
 }
 if(currentTab==='training')scheduleChartPaint();if(currentTab==='models')drawSelectionMetrics();}
let lastNetworkSignature='';
function drawGraph(){const svg=$('networkGraph');const last=latestTelemetry.at(-1);const peers=(run.running&&Array.isArray(last?.connected_peers))?last.connected_peers.slice(0,24):[];const actualPeerCount=run.running&&Array.isArray(last?.connected_peers)?last.connected_peers.length:0;const cx=380,cy=210;
 const signature=JSON.stringify([run.running,peers,actualPeerCount,lang]);
 if(signature===lastNetworkSignature&&svg.childNodes.length)return;
 lastNetworkSignature=signature;svg.replaceChildren();
 for(let i=0;i<peers.length;i++){const a=(i/peers.length)*2*Math.PI-Math.PI/2;const x=cx+Math.cos(a)*245,y=cy+Math.sin(a)*143;svg.append(svgEl('line',{x1:cx,y1:cy,x2:x,y2:y,stroke:'#376c50','stroke-width':2}));svg.append(svgEl('circle',{cx:x,cy:y,r:26,fill:'#193d2b',stroke:'#379966','stroke-width':2}));svg.append(svgEl('text',{x,y:y+5,'text-anchor':'middle',fill:'#b4f2ce','font-size':14},String(i+1).padStart(2,'0')));svg.append(svgEl('text',{x,y:y+43,'text-anchor':'middle',fill:'#749f85','font-size':10},short(peers[i],12)));}
 svg.append(svgEl('circle',{cx,cy,r:37,fill:'#10b981',stroke:'#b5ffdb','stroke-width':2}));svg.append(svgEl('text',{x:cx,y:cy+5,'text-anchor':'middle',fill:'#082014','font-size':14,'font-weight':'bold'},'SELF'));
 if(actualPeerCount>peers.length)svg.append(svgEl('text',{x:cx,y:280,'text-anchor':'middle',fill:'#8cbea0','font-size':11},'+'+(actualPeerCount-peers.length)+' more directly connected peers'));
 if(!peers.length)svg.append(svgEl('text',{x:cx,y:325,'text-anchor':'middle',fill:'#739784','font-size':14},t('noNetwork')));}
let pollPending=false,evalPending=false,historyModel=null;
async function poll(){if(pollPending)return;pollPending=true;try{const result=await api('status');run=result;latestTelemetry=result.telemetry||[];if(graphRoom()!==historyModel){historyModel=graphRoom();historyVersion++;chartTelemetry=[];chartHistoryAxis='steps';lastHistoryFetch=0;}if(currentTab==='training'&&graphRoom())void refreshChartHistory().catch(()=>{});if(result.checkpoint_ready)setText('storageStatus',result.checkpoint_file);window.__kciaBridgeReady=true;drawRun();if(currentTab==='network')drawGraph();const value=result.logs||'—';if(value!==lastLog){const log=$('logs');log.textContent=value.split('\n').slice(-9).join('\n');lastLog=value;}
 }catch(e){window.__kciaBridgeReady=false;console.warn('KCIA status unavailable',e);}finally{pollPending=false;}}
async function loopEval(){if(evalPending)return;evalPending=true;try{await pollEval();}catch(e){const msg=String(e?.message||e);if(msg.includes('RPC timeout')){setText('evalStatus','RECONNECTING');setText('evalResult','状態取得を再試行しています（推論は自動再送しません）…');}else{setText('evalStatus','ERROR');setText('evalResult','Inference status error: '+msg);}}finally{evalPending=false;}}
// Objective configuration is a ROOM-CREATION concern; place its existing
// validated controls directly below model identity instead of TRAINING.
const newModelPane=$('panel-new');
if(newModelPane&&$('mixedPanel')){
  const panel=$('mixedPanel');
  panel.classList.add('new-objective-panel');
  // Keep the editor out of the fixed-height NEW MODEL screen. Only display
  // it in a scrollable dialog invoked explicitly by the user.
  $('objectiveDialogBody').append(panel);
  for(const id of ['mixPtEnabled','mixSftEnabled','mixPpoEnabled','mixPrefEnabled']){
    $(id).addEventListener('change',()=>{
      const useMixed=get('mixSftEnabled')==='on'||get('mixPpoEnabled')==='on'||get('mixPrefEnabled')==='on';
      $('mixEnabled').value=useMixed?'on':'off';
      syncMixed();updateObjectiveSummary();
    });
  }
  const dialog=$('objectiveDialog');
  let priorObjectiveFocus=null;
  function updateObjectiveSummary(){
    const mode=[['PT','mixPtEnabled'],['SFT','mixSftEnabled'],[get('mixRlAlgorithm').toUpperCase(),'mixPpoEnabled'],['Preference-SFT','mixPrefEnabled']].filter(x=>get(x[1])==='on').map(x=>x[0]).join(' + ');
    const sft=get('mixSftHfRepo')||'未設定';
    const ppo=get('mixPpoHfRepo')||'未設定';
    setText('objectiveSummary',mode+(get('mixSftEnabled')==='off'&&get('mixPpoEnabled')==='off'?'':(' · SFT: '+sft+' · PPO: '+ppo)));
  }
  refreshObjectiveSummary=updateObjectiveSummary;
  function openObjectiveDialog(){
    priorObjectiveFocus=document.activeElement;
    dialog.hidden=false;
    $('objectiveDialogBody').scrollTop=0;
    $('objectiveClose').focus();
  }
  function closeObjectiveDialog(){
    if(dialog.hidden)return;
    // Hub selection is a nested dialog; close that first.
    if(!$('hubPicker').hidden){closeHubPicker();}
    dialog.hidden=true;
    updateObjectiveSummary();updateNewObjectiveQuick();
    if(priorObjectiveFocus && priorObjectiveFocus.isConnected && priorObjectiveFocus.focus)priorObjectiveFocus.focus();
  }
  $('chooseObjectives').addEventListener('click',openObjectiveDialog);
  for(const id of ['objectiveClose','objectiveCancel','objectiveApply','objectiveBackdrop']){
    $(id).addEventListener('click',closeObjectiveDialog);
  }
  document.addEventListener('keydown',e=>{
    if(dialog.hidden || !$('hubPicker').hidden || !$('resetDialog').hidden)return;
    if(e.key==='Escape'){e.preventDefault();closeObjectiveDialog();return;}
    if(e.key==='Tab'){
      const fields=Array.from(dialog.querySelectorAll('button,input,select,textarea,summary,[tabindex]'))
        .filter(el=>!el.disabled&&!el.hidden&&el.getClientRects().length>0);
      if(!fields.length)return;
      const first=fields[0],last=fields[fields.length-1];
      if(e.shiftKey&&document.activeElement===first){e.preventDefault();last.focus();}
      else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first.focus();}
    }
  });
  $('mixEnabled').addEventListener('change',updateObjectiveSummary);
  $('objectiveDialogBody').addEventListener('input',updateNewObjectiveQuick);
  $('objectiveDialogBody').addEventListener('change',updateNewObjectiveQuick);
  updateObjectiveSummary();
  const refresh=$('trainReinitEvery')?.closest('label');
  if(refresh){const section=create('div','new-optimization-panel');
    const heading=create('strong','','OPTIMIZATION · ROOM POLICY');
    const description=create('p','tiny muted','ReLoRA refresh after N signed publications. Default 20 for new rooms; existing rooms stay pinned.');
    section.append(heading,description,refresh);newModelPane.append(section);}
}
// v150.65: private dataset editor, independent of NEW MODEL and signed defaults.
let peerDataState=null,peerDataBusy=false;
function peerSummary(){
 const d=peerDataState;
 $('peerDataOpen').disabled=!d||d.room!==get('room');
 if(!d){setText('peerDataSummary','保存済みルームを選択してください');return;}
 const items=['PT: '+(d.pt_sources.length?'独自 '+d.pt_sources.map(x=>x.repo).join(', '):'ルーム既定')];
 for(const role of ['sft','ppo'])if(!d.legacy_mixed&&(d.task||'causal-lm')==='causal-lm'){
  const e=d.choices[role]||{mode:'room'},offered=!!d.room_mixed?.[role+'_hf_repo'],name=role==='ppo'?(e.algorithm||d.room_mixed?.rl_algorithm||'ppo').toUpperCase():'SFT';
  items.push(name+': '+(e.mode==='off'||(e.mode==='room'&&!offered)?'OFF':e.mode==='room'?'ルーム既定':e.fields?.[role+'_hf_repo']||'ローカルJSONL'));
 }
 if(d.legacy_mixed)items.push('旧形式のRL/SFT設定は従来の設定を維持');
 setText('peerDataSummary',items.join(' · '));
}
async function loadPeerData(room){const d=await api('peerData',{room});if(get('room')!==room)return;peerDataState=d;peerPtSources=d.pt_sources||[];$('peerPtMode').value=peerPtSources.length?'custom':'room';peerSummary();}
function privateMixedPayload(){if(peerDataState?.room===get('room')&&!peerDataState.legacy_mixed){if(!peerDataState.effective_mixed)throw Error('個別データセットの設定が無効です。TRAINING → 個別データセットで修正してください');return peerDataState.effective_mixed;}return mixedPayload();}
function pdInput(root,label,value='',type='text',wide=false){const l=create('label',wide?'wide':'');l.append(create('span','',label));const i=create('input');i.type=type;i.value=value??'';l.append(i);root.append(l);return i;}
function pdSelect(root,label,opts,value){const l=create('label');l.append(create('span','',label));const s=create('select');for(const [key,name] of opts){const o=create('option','',name);o.value=key;s.append(o);}s.value=value;l.append(s);root.append(l);return s;}
function pdButton(root,label,fn){const b=create('button','secondary',label);b.type='button';b.addEventListener('click',safe(label,fn));root.append(b);return b;}
function pdActions(root){const n=create('div','peer-data-actions');root.append(n);return n;}
function pdRole(root,title,desc){const n=create('section','peer-data-role');n.append(create('h3','',title),create('div','muted peer-data-default',desc));root.append(n);return n;}
let peerDataFieldSerial=0;
function pdHubFields(root,role,initial,columns){
 const grid=create('div','peer-data-fields');root.append(grid);
 const repo=pdInput(grid,'Hugging Face repository',initial.repo||'','text',true),revision=pdInput(grid,'固定コミット SHA',initial.revision||'','text',true),config=pdInput(grid,'Config',initial.config||''),split=pdInput(grid,'Split',initial.split||'train');
 const acts=pdActions(root),note=create('div','tiny muted','コミット固定・列マッピングを確認してください。');root.append(note);
 const serial=++peerDataFieldSerial,configList=create('datalist'),splitList=create('datalist');configList.id='peerDataConfig'+serial;splitList.id='peerDataSplit'+serial;config.setAttribute('list',configList.id);split.setAttribute('list',splitList.id);root.append(configList,splitList);let knownVariants=[];
 const suggest=(list,values)=>list.replaceChildren(...[...new Set(values)].filter(Boolean).map(v=>{const o=create('option');o.value=v;return o;}));
 const suggestSplits=()=>suggest(splitList,[...knownVariants.filter(v=>!config.value||v.config===config.value).map(v=>v.split),ALL_HF_SPLITS]);config.addEventListener('input',suggestSplits);
 const colInputs={};for(const [k,v] of Object.entries(columns))colInputs[k]=pdInput(grid,k,v);
 repo.addEventListener('input',()=>{revision.value='';config.value='';knownVariants=[];suggest(configList,[]);suggestSplits();});
 const room=get('room');const current=()=>!$('peerDataDialog').hidden&&get('room')===room&&root.isConnected;
 const fill=info=>{repo.value=info.repo;revision.value=info.revision;const variants=info.variants||[],configs=[...new Set(variants.map(v=>v.config))];knownVariants=variants;suggest(configList,configs);config.value=configs.length===1?configs[0]:'';split.value=variants.some(v=>v.split==='train')?'train':variants.length===1?variants[0].split:ALL_HF_SPLITS;suggestSplits();note.textContent=variants.length?'候補: '+variants.slice(0,12).map(v=>v.config+'/'+v.split).join(', '):'コミット固定済み。Config・Splitは必要に応じて指定してください。';};
 const search=pdButton(acts,'Hubから探す',async()=>{await openHubPicker(role,search);});search.peerDataChoose=fill;search.peerDataCurrent=current;
 pdButton(acts,'SHA固定・Split確認',async()=>{const id=repo.value.trim();const info=await api('mixPinDataset',{repo:id});if(current()&&repo.value.trim()===id)fill(info);});
 return {read:()=>({repo:repo.value.trim(),revision:revision.value.trim(),config:config.value.trim(),split:split.value.trim(),columns:Object.fromEntries(Object.entries(colInputs).map(([k,v])=>[k,v.value.trim()]))}),note,colInputs,acts,current};
}
function pdCriticEditor(card,shared,entry){
 const panel=create('div','peer-data-role');card.append(panel);panel.append(create('strong','','VALUE CRITIC · PPO'));
 const inherited=entry.critic||{},defaults={critic_kind:'mlp',critic_hidden:32,critic_lr:.001,critic_init:'',critic_hf_repo:'',critic_hf_revision:'',critic_hf_loader:'sequence_classification',critic_hf_device:'cpu',critic_hf_max_length:512,critic_hf_head_init:'new',critic_offpolicy:'auto',ppo_value_coef:.5,ppo_gamma:.99,ppo_gae_lambda:.95,ppo_critic_grad_norm:0},v={...defaults,...shared,...inherited};
 const mode=pdSelect(panel,'Critic 設定',[['room','ルーム既定 / 標準'],['custom','自分専用の Critic']],entry.critic?'custom':'room');
 const box=create('div','peer-data-fields');panel.append(box);
 const kind=pdSelect(box,'Critic アーキテクチャ',[['mlp','MLP'],['linear','Linear'],['hf','Hugging Face']],v.critic_kind);
 const numeric={};for(const [key,label,min,max,step] of [['critic_hidden','Hidden size',8,512,1],['critic_lr','Critic 学習率',.0000001,.1,.0000001],['ppo_value_coef','Value loss coefficient',0,10,.01],['ppo_gamma','Gamma',.01,1,.01],['ppo_gae_lambda','GAE lambda',.01,1,.01],['ppo_critic_grad_norm','Critic gradient norm',0,100,.1]]){const el=pdInput(box,label,v[key],'number');el.min=min;el.max=max;el.step=step;numeric[key]=el;}
 const offpolicy=pdSelect(box,'Off-policy 補正',[['auto','Auto'],['gae','GAE'],['trajectory_is','Trajectory IS']],v.critic_offpolicy);
 const local=create('div','wide');box.append(local);const init=pdInput(local,'初期 Critic (.safetensors)',v.critic_init);pdButton(local,'Critic ファイルを選択',async()=>{const result=await api('pickMixFile',{kind:'critic'});if(init.isConnected&&!$('peerDataDialog').hidden&&result.path)init.value=result.path;});
 const hub=create('div','wide peer-data-fields');box.append(hub);const repo=pdInput(hub,'HF Critic repository',v.critic_hf_repo,'text',true),revision=pdInput(hub,'Critic 固定コミット SHA',v.critic_hf_revision,'text',true);
 const current=()=>panel.isConnected&&!$('peerDataDialog').hidden;
 const fill=info=>{repo.value=info.id;revision.value=info.revision;};
 repo.addEventListener('input',()=>{revision.value='';});
 const acts=pdActions(hub);const search=pdButton(acts,'Critic を Hub から探す',()=>openHubPicker('critic',search));search.peerDataChoose=fill;search.peerDataCurrent=current;
 pdButton(acts,'Critic SHA 固定',async()=>{const id=repo.value.trim(),info=await api('rewardInspect',{repo:id});if(current()&&repo.value.trim()===id)fill(info);});
 const loader=pdSelect(hub,'Critic モデル形式',[['sequence_classification','Sequence classification'],['token_classification','Token classification']],v.critic_hf_loader),device=pdSelect(hub,'Critic デバイス',[['cpu','CPU'],['cuda','CUDA'],['mps','MPS']],v.critic_hf_device),head=pdSelect(hub,'Value head 初期化',[['new','新規スカラーヘッド'],['pretrained','学習済みスカラーヘッド']],v.critic_hf_head_init);
 const maxlen=pdInput(hub,'Critic 最大トークン数',v.critic_hf_max_length,'number');maxlen.min=16;maxlen.max=8192;maxlen.step=1;
 panel.append(create('small','muted','Critic は報酬モデルとは別です。構造の変更時は未公開の Actor/Critic チェックポイントを退避する場合があります。'));
 const sync=()=>{box.hidden=mode.value!=='custom';hub.hidden=kind.value!=='hf';local.hidden=kind.value==='hf';numeric.critic_hidden.parentElement.hidden=kind.value!=='mlp';};mode.addEventListener('change',sync);kind.addEventListener('change',sync);sync();
 return {panel,read:()=>{if(panel.hidden||mode.value!=='custom')return {};const out={critic_kind:kind.value,critic_offpolicy:offpolicy.value,...Object.fromEntries(Object.entries(numeric).map(([key,el])=>[key,Number(el.value)])),critic_init:kind.value==='hf'?'':init.value.trim()};if(kind.value==='hf')Object.assign(out,{critic_hf_repo:repo.value.trim(),critic_hf_revision:revision.value.trim(),critic_hf_loader:loader.value,critic_hf_device:device.value,critic_hf_head_init:head.value,critic_hf_max_length:Number(maxlen.value)});return {critic:out};}};
}
let peerDataRead=null;
function renderPeerDataEditor(reset=false){
 const d=peerDataState,root=$('peerDataEditors');root.replaceChildren();if(!d)return;
 const pt=pdRole(root,'PT · 事前学習','ルーム既定: '+d.room_pt.map(x=>x.repo+' / '+x.split).join(', '));
 const ptMode=pdSelect(pt,'使用するデータ',[['room','ルーム既定'],['custom','自分のHubデータセット']],!reset&&d.pt_sources.length?'custom':'room');
 const ptBox=create('div','peer-data-fields wide');pt.append(ptBox);const ptReaders=[];
 const task=get('task'),defaultColumns=task==='seq2seq-lm'?{input:'input',target:'target'}:task==='sequence-classification'?{text:'text',label:'label'}:{text:'text'};
 function addPt(source={}){if(ptReaders.length>=12)throw Error('PTデータセットは最大12件');const row=create('div','peer-data-pt-row wide');ptBox.insertBefore(row,add);const h=pdHubFields(row,'pt',source,source.columns||defaultColumns);const weight=pdInput(row,'混合比重',source.weight||1,'number');const reader=()=>{const x=h.read();return {...x,config:x.config||null,weight:Number(weight.value)};};ptReaders.push(reader);pdButton(row,'このデータセットを削除',()=>{row.remove();ptReaders.splice(ptReaders.indexOf(reader),1);});}
 const add=pdButton(ptBox,'＋ PTデータセット',()=>addPt());add.classList.add('wide');for(const s of reset?[]:d.pt_sources)addPt(s);if(!ptReaders.length)addPt();ptBox.hidden=ptMode.value==='room';ptMode.addEventListener('change',()=>{ptBox.hidden=ptMode.value==='room';});
 const readers={};
 for(const role of ['sft','ppo']){
  const shared=d.room_mixed||{},offered=!!shared[role+'_hf_repo'],name=role==='sft'?'SFT · 教師あり学習':((offered?(shared.rl_algorithm||'ppo').toUpperCase():'PPO / GRPO')+' · 強化学習');
  if(d.legacy_mixed||(d.task||'causal-lm')!=='causal-lm'){pdRole(root,name,d.legacy_mixed?'旧署名ルーム: 既存の学習ポリシーを維持します。':'Causal LM のみ対応');continue;}
  const prefix=role+'_hf_',other=role==='sft'?'response':'reference',e=reset?{mode:'room'}:d.choices[role]||{mode:'room'},f=e.mode==='custom'?e.fields:shared;
  const card=pdRole(root,name,offered?'ルーム既定: '+shared[prefix+'repo']+' / '+shared[prefix+'split']+(role==='ppo'?' · Reward: '+shared.ppo_reward:''):'ルーム既定なし · このピアで独自に有効化できます');
  const mustUse=offered&&(role==='sft'?Number(shared.sft_pref_coef)>0:!!shared.distributed_critic||Number(shared.ppo_reference_aux_coef)>0);
  const mode=pdSelect(card,'使用するデータ',[...(offered?[['room','ルーム既定']]:[]),['custom','自分のデータセット'],...(!mustUse?[['off','このピアでは学習しない']]:[])],mustUse&&e.mode==='off'?'room':!offered&&e.mode==='room'?'off':e.mode);if(mustUse)card.append(create('small','muted','署名済み共有機能との互換性により、この学習データは必須です。'));
  const custom=create('div','peer-data-role');card.append(custom);const source=pdSelect(custom,'データ形式',[['hf','Hugging Face Hub'],['local','ローカル JSONL']],f?.[role+'_jsonl']?'local':'hf');
  const algorithm=role==='ppo'&&!offered?pdSelect(custom,'強化学習方式',[['ppo','PPO'],['grpo','GRPO']],e.algorithm||'ppo'):null;
  const hub=create('div');custom.append(hub);const initial={repo:f?.[prefix+'repo']||'',revision:f?.[prefix+'revision']||'',config:f?.[prefix+'config']||'',split:f?.[prefix+'split']||'train'};
  const cols={prompt:f?.[prefix+'prompt_column']||'prompt',[other]:f?.[prefix+other+'_column']||other};if(role==='sft')cols.rejected=f?.[prefix+'rejected_column']||'rejected';
  const h=pdHubFields(hub,role,initial,cols);
  pdButton(h.acts,'列を検証',async()=>{const x=h.read(),sig=JSON.stringify(x);h.note.textContent='最初の行を検証中…';const result=await api('mixProbeDataset',{role,repo:x.repo,revision:x.revision,config:x.config,split:x.split,prompt_column:x.columns.prompt,[other+'_column']:x.columns[other],rejected_column:x.columns.rejected,require_rejected:role==='sft'&&Number(shared.sft_pref_coef)>0,reward:shared.ppo_reward||'token_match'});if(h.current()&&JSON.stringify(h.read())===sig){if(result.mode==='columns'){h.colInputs.prompt.value=result.prompt_column;h.colInputs[other].value=result[other+'_column'];}h.note.textContent='確認済み: '+result.columns.join(', ');}});
  const local=create('div');custom.append(local);const file=pdInput(local,'JSONL ファイル',f?.[role+'_jsonl']||'','text',true);pdButton(local,'ファイルを選択',async()=>{const v=await api('pickMixFile',{kind:role});if(! $('peerDataDialog').hidden&&file.isConnected&&v.path)file.value=v.path;});
  local.append(create('small','muted',role==='sft'?'必要なキー: prompt / response'+(Number(shared.sft_pref_coef)>0?' / rejected':''):'必要なキー: prompt'+(shared.ppo_reward==='hf_model'?'':' / reference')));
  const critic=role==='ppo'&&!shared.distributed_critic&&!shared.critic_rollout_gossip?pdCriticEditor(card,shared,e):null;
  if(role==='ppo'&&!critic)card.append(create('small','muted','共有署名 Critic: 構造とハイパーパラメータはルームで固定されます。'));
  const sync=()=>{custom.hidden=mode.value!=='custom';hub.hidden=source.value!=='hf';local.hidden=source.value!=='local';if(critic)critic.panel.hidden=mode.value==='off'||(algorithm?algorithm.value:shared.rl_algorithm||'ppo')!=='ppo';};mode.addEventListener('change',sync);source.addEventListener('change',sync);if(algorithm)algorithm.addEventListener('change',sync);sync();
  readers[role]=()=>{const valueOptions=critic?critic.read():{};if(mode.value!=='custom')return {mode:mode.value,...valueOptions};const alg={...(algorithm?{algorithm:algorithm.value}:{}),...valueOptions};if(source.value==='local')return {mode:'custom',...alg,fields:{[role+'_jsonl']:file.value.trim()}};const x=h.read(),fields={[prefix+'repo']:x.repo,[prefix+'revision']:x.revision,[prefix+'config']:x.config,[prefix+'split']:x.split};for(const [key,val] of Object.entries(x.columns))fields[prefix+key+'_column']=val;return {mode:'custom',...alg,fields};};
 }
 peerDataRead=()=>({room:d.room,pt_sources:ptMode.value==='custom'?ptReaders.map(r=>r()):[],choices:Object.fromEntries(Object.entries(readers).map(([role,r])=>[role,r()]))});
 setText('peerDataNotice',run.running&&run.model_id===d.room?'学習中: 保存後は切断してから開始してください（単なる一時停止・再開では変更されません）。':'保存後、次回の学習起動時に適用されます。PPOから変更時は未公開のローカル状態を退避し、署名済み履歴から再開する場合があります。');
}
function closePeerData(){if(peerDataBusy)return;if(!$('hubPicker').hidden&&hubPickerReturn?.peerDataChoose)closeHubPicker();$('peerDataDialog').hidden=true;$('peerDataOpen').focus();}
$('peerDataOpen').addEventListener('click',()=>{if(!peerDataState||peerDataState.room!==get('room'))return;$('peerDataDialog').hidden=false;renderPeerDataEditor();$('peerDataClose').focus();});
for(const id of ['peerDataClose','peerDataBackdrop'])$(id).addEventListener('click',closePeerData);
$('peerDataReset').addEventListener('click',()=>{if(!peerDataBusy)renderPeerDataEditor(true);});
$('peerDataSave').addEventListener('click',safe('Save peer datasets',async()=>{if(peerDataBusy||!peerDataRead)return;const payload=peerDataRead();if(payload.room!==get('room'))throw Error('ルームが変わりました');if($('peerDataEditors').querySelector('select')?.value==='custom'&&!payload.pt_sources.length)throw Error('PTデータセットを追加してください');peerDataBusy=true;$('peerDataSave').disabled=true;try{const d=await api('savePeerData',payload);if(get('room')!==payload.room)return;peerDataState=d;peerPtSources=d.pt_sources;$('peerPtMode').value=peerPtSources.length?'custom':'room';peerSummary();setText('peerDataNotice','保存しました。次回の学習起動から適用されます。PPOから変更時は未公開ローカル状態を退避する場合があります。');notify('個別データセットを保存しました');}catch(e){setText('peerDataNotice',String(e.message||e));throw e;}finally{peerDataBusy=false;$('peerDataSave').disabled=false;}}));
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('peerDataDialog').hidden&&$('hubPicker').hidden)closePeerData();});

let deviceProbeStarted=false;
function ensureDeviceCapabilities(){
 if(deviceProbeStarted)return;
 deviceProbeStarted=true;
 void api('device').then(dev=>{
   if(!dev)return;
   setText('deviceLabel',String(dev.device).toUpperCase());
   setText('hardwareSummary','RAM '+(dev.ram_bytes/1073741824).toFixed(1)+' GiB · VRAM '+(dev.vram_bytes/1073741824).toFixed(1)+' GiB');
   capabilities=dev;
   const mps=$('trainComputeDevice').querySelector('option[value="mps"]');if(mps)mps.disabled=!dev.mps_available;
   const cuda=$('trainComputeDevice').querySelector('option[value="cuda"]');if(cuda)cuda.disabled=!dev.cuda_available;
 }).catch(e=>{
   // Do not permanently lock device detection after a timed-out probe.
   deviceProbeStarted=false;
   setText('hardwareSummary','Device probe unavailable: '+String(e.message||e).slice(0,70));
 });
}
let bootTimersInstalled=false;
async function boot(){
 if(startup)return bootPromise;
 startup=true;
 window.__kciaBridgeReady=false;
 bootPromise=(async()=>{
 try{
   const settings=await api('defaults');
   startupPreferredRoom=settings.last_training_room||settings.last_room||null;
   for(const id of ['room','model','revision','task','ws','seed','kind'])$(id).value=settings[id];
   $('modelInitialization').value=settings.initialization;
   lastModelForRevision=settings.model;
   $('networkMode').value=settings.ws.startsWith('wss://')?'internet':'local';
   $('modelScope').value=settings.ws.startsWith('wss://')?'public':'all';
   for(const [key,id] of Object.entries({reinit_every:'trainReinitEvery',lr:'trainLr',disk_cache_fraction:'trainDiskCacheFraction',wide_lora_rank:'trainWideRank',push_fanout:'trainPushFanout',max_journal_gb:'trainJournalMaxGb'}))$(id).value=settings[key];
   $('trainPublishMode').value=settings.publish_mode||'wan';
   $('trainLocalSteps').value=String(settings.local_steps||32);
   $('trainSnapshotPriority').value=settings.snapshot_priority||'training';
   $('trainTurnTransport').value=settings.turn_transport||'auto';
   $('trainRelayOnly').value=settings.relay_only?'on':'off';
   $('trainBanditWireCost').value=String(settings.bandit_wire_cost??0.08);
   $('trainPartialLohaFraction').value=String(settings.partial_loha_fraction??1);
   $('trainStalenessHalfLife').value=String(settings.staleness_half_life_events??0);
   $('trainDilocoInnerSteps').value=String(settings.diloco_inner_steps??0);
   for(const [key,id,defaultValue] of [
     ['resource_cpu_threads','trainResourceCpuThreads',4],
     ['resource_max_memory_gib','trainResourceRamGib',0],
     ['resource_gpu_fraction','trainResourceGpuFraction',.8],
     ['resource_train_minutes','trainResourceTrainMinutes',0],
     ['max_global_delta_rms','trainMaxGlobalDeltaRms',1.]])$(id).value=String(settings[key]??defaultValue);
   updatePublishControls();
   $('trainStreamingBase').value=settings.streaming_base?'on':'off';
   sources=settings.sources||[];
   syncCreationMode(false);drawSources();
   window.__kciaBridgeReady=true;
   // These are deliberately detached; every UI event handler is already live.
   void poll();
   await refreshModels();
   const preferred=startupPreferredRoom;
   const entry=preferred?models.find(x=>x.room_id===preferred&&x.local):null;
   if(entry&&!selectedByUser){
     // Restore the last *trained* local room, not the highest-ranked public
     // room. A saved private room may require the ALL directory filter.
     selected=entry;
     selectedByUser=true;
     if(get('modelScope')==='public'&&!entry.on_wan&&!entry.wan_registered)
       $('modelScope').value='all';
     drawModels();drawSelection();
     try{
       await selectModel();
       notify(lang==='ja'?'前回の学習モデルを復元しました':'Previous training model restored');
     }catch(e){
       // Keep the selected card so a subsequent Start can retry loading.
       // Do not invent a new room or use unrelated public models.
       notify('Resume selection: '+String(e.message||e),true);
     }
   }
   startupPreferredRoom=null;
   // Device detection imports PyTorch. Do not invoke it during first paint;
   // only request when user actually opens model creation or training.
   if(!bootTimersInstalled){
     bootTimersInstalled=true;
     void refreshUpdate(true);
     setInterval(()=>void refreshUpdate(false),15000);
     setInterval(()=>void refreshUpdate(true),6*60*60*1000);
     setInterval(()=>{if(!document.hidden)void poll();},900);
     setInterval(()=>{if(!document.hidden&&(currentTab==='eval'||queuedEval))void loopEval();},3500);
     setInterval(()=>{if(!document.hidden&&currentTab==='eval')void updateCheckpoints().catch(()=>{});},8000);
     // Refresh the visible WAN directory, not the training telemetry loop.
     setInterval(()=>{if(!document.hidden&&currentTab==='models'&&get('networkMode')==='internet')
       void refreshModels({automatic:true}).catch(()=>{});},15000);
   }
 }catch(e){
   notify('GUI initialization: '+String(e.message||e),true);
   window.__kciaBridgeReady=false;
   startup=false;
 }finally{
   startupPreferredRoom=null;
 }
 })();
 try{return await bootPromise;}
 finally{if(!startup)bootPromise=null;}
}
// Native window operations must be fire-and-forget. In particular, awaiting
// destroy() through the RPC that belongs to the destroyed WebView can deadlock.
for(const [button,action] of [['windowMinimize','minimize'],['windowMaximize','toggle_maximize'],['windowClose','close']]){
 $(button).addEventListener('click',(event)=>{
   event.stopPropagation();
   const method=window.pywebview?.api?.window_action;
   if(typeof method!=='function'){
     notify('Window controls are not ready yet',true);
     return;
   }
   // Queue in Python and acknowledge immediately; never block the UI on OS
   // fullscreen/resize/window-destruction events.
   Promise.resolve().then(()=>method({action})).catch(e=>{
     notify('Window: '+String(e?.message||e),true);
   });
 });
}
window.addEventListener('pywebviewready',()=>{void boot();});
document.addEventListener('visibilitychange',()=>{if(!document.hidden){void poll();scheduleChartPaint(true);if(currentTab==='models'&&window.__kciaBridgeReady)void refreshModels({automatic:true}).catch(()=>{});}});
// A transient pywebview injection failure is recoverable without relaunching.
setInterval(()=>{if(!startup&&ready())void boot();},6000);
window.addEventListener('error',e=>{
  const message=String(e.message||'JavaScript error');
  console.error('KCIA UI error',message);
});
window.addEventListener('unhandledrejection',e=>{
  const message=String(e.reason?.message||e.reason||'Async UI error');
  notify('GUI: '+message.slice(0,160),true);
});
// Destructive test reset: preview and explicit typed confirmation are mandatory.
let resetPreviewId=null;
function syncResetConfirmation(){
  $('resetExecute').disabled=!(resetPreviewId&&$('resetConfirmation').value==='DELETE KCIA');
}
function closeResetDialog(){
  $('resetDialog').hidden=true;resetPreviewId=null;$('resetConfirmation').value='';
  syncResetConfirmation();
}
$('resetAllData').addEventListener('click',()=>{
  $('resetDialog').hidden=false;resetPreviewId=null;
  $('resetConfirmation').value='';setText('resetPreviewResult','削除対象を確認してください。');
  syncResetConfirmation();$('resetPreview').focus();
});
for(const id of ['resetCancel','resetCancelBottom','resetBackdrop'])
  $(id).addEventListener('click',closeResetDialog);
$('resetIncludeCli').addEventListener('change',()=>{
  resetPreviewId=null;$('resetConfirmation').value='';syncResetConfirmation();
  setText('resetPreviewResult','削除対象が変わりました。再度プレビューしてください。');
});
$('resetPreview').addEventListener('click',safe('Reset preview',async()=>{
  const r=await api('resetPreview',{include_cli_defaults:$('resetIncludeCli').checked});
  resetPreviewId=r.preview_id;
  $('resetConfirmation').value='';syncResetConfirmation();
  const size=(r.total_bytes/1024/1024).toFixed(2);
  setText('resetPreviewResult',[
    'データ保存先: '+r.root,
    '削除対象: '+r.total_entries+'個 / '+size+' MiB',
    ...(r.targets.length?r.targets.map(x=>'• '+x.path+' ('+x.entries+'件)'):['対象データなし'])
  ].join('\n'));
}));
$('resetConfirmation').addEventListener('input',syncResetConfirmation);
$('resetExecute').addEventListener('click',safe('Reset KCIA',async()=>{
  if($('resetExecute').disabled||!resetPreviewId)return;
  const preview_id=resetPreviewId;
  $('resetExecute').disabled=true;
  const r=await api('resetRequest',{
    preview_id,confirmation:$('resetConfirmation').value,
    include_cli_defaults:$('resetIncludeCli').checked
  });
  if(!r?.scheduled)throw Error('Reset was not scheduled');
  setText('resetPreviewResult','全消去が確定しました。ウィンドウを終了し、ロック解除後に削除します。');
  const windowMethod=window.pywebview?.api?.window_action;
  if(typeof windowMethod==='function'){
    Promise.resolve().then(()=>windowMethod({action:'close'})).catch(e=>{
      notify('Reset scheduled. Close the application manually: '+String(e),true);
    });
  }else{
    notify('Reset scheduled. Close the application to complete deletion.',true);
  }
}));
translate();void boot();
