"""Business logic behind KCIA's embedded WebView desktop UI.

No HTTP listener is created. It does not execute custom model code.
Room manifests only contain validated, hash-pinned metadata.
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import threading
import shutil
import subprocess
import sys
import datetime
import time
import math
from pathlib import Path

from .gui import DesktopController
from .diagnostic_files import cap_log, log_tail, cleanup_eval_scratch, CompletedLogs
from .room_manifest import (make_hf_manifest, manifest_digest, validate_manifest,
                            validate_hf_sources, load_manifest)
from .roomid import create_room_id, validate_room, fetch_room_manifest, list_public_rooms, register_room_manifest
from .profiles import allocate_profile
from .webview_validation_v110 import check_signaling_url, _exclusive_manifest_lock
from .network_defaults import WAN_SIGNALING_URL, LOCAL_DEBUG_SIGNALING_URL


class WebviewController:
    def __init__(self, workdir: Path | None = None):
        if workdir is None:
            from .storage_location import choose_data_root, pin_data_root
            self.workdir = choose_data_root()
            pin_data_root(self.workdir)
        else:
            self.workdir = Path(workdir).resolve()
        self.train = DesktopController()
        self.lock = threading.RLock()
        self._full_reset_armed = False
        self.imported: dict[str, dict] = {}
        self.profiles = {}  # one stable, exclusive profile per GUI instance / room
        self._retired_logs = CompletedLogs()
        self._bench_proc = None
        self._bench_log = None
        self._bench_output = None
        self._telemetry_path = None
        self._checkpoint_path = None
        self._model_storage_path = None
        self._pause_file = None
        self._current_room = None
        self._snapshot_request_file = None
        self._live_eval_job = None
        self._live_eval_room = None
        self._eval_proc = None
        self._eval_room = None
        self._eval_result = None
        self._eval_log = None
        self._eval_options = None
        self._eval_cpu_retry_attempted = False
        self._last_gui_status = {'running':False,'telemetry':[],'logs':'','model_id':None}


    def _room_path(self, room: str) -> Path:
        validate_room(room)
        return self.workdir / '.kcia-gui' / 'rooms' / room / 'manifest.json'

    def _last_room_file(self):
        return self.workdir / '.kcia-gui' / 'last-room.txt'

    def _remember_room(self, room: str):
        validate_room(room)
        location = self._last_room_file()
        location.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
        temporary = location.with_name('.last-room-'+secrets.token_hex(8))
        fd = os.open(temporary, os.O_WRONLY|os.O_CREAT|os.O_EXCL|
                     getattr(os,'O_NOFOLLOW',0),0o600)
        try:
            with os.fdopen(fd,'w',encoding='ascii') as out:
                out.write(room+'\n');out.flush();os.fsync(out.fileno())
            os.replace(temporary,location)
        finally:
            temporary.unlink(missing_ok=True)

    def _last_room(self):
        try:
            value=self._last_room_file().read_text(encoding='ascii').strip()
            if self._room_path(value).is_file():
                return value
        except (OSError,UnicodeError,ValueError):
            pass
        return None

    def _last_training_room_file(self):
        return self.workdir / '.kcia-gui' / 'last-training-room.txt'

    def _remember_training_room(self, room: str):
        """Persist only *launched* rooms, separately from browsing/selecting."""
        validate_room(room)
        location = self._last_training_room_file()
        location.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        temporary = location.with_name('.last-training-room-' + secrets.token_hex(8))
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                     getattr(os, 'O_NOFOLLOW', 0), 0o600)
        try:
            with os.fdopen(fd, 'w', encoding='ascii') as out:
                out.write(room + '\n')
                out.flush()
                os.fsync(out.fileno())
            os.replace(temporary, location)
        finally:
            temporary.unlink(missing_ok=True)

    def _last_training_room(self):
        """Use actual launches, with a telemetry migration path for older GUIs.

        Selecting another model should not erase the last trained model. A
        damaged or deleted preference must never cause an invalid room load.
        """
        try:
            value = self._last_training_room_file().read_text(encoding='ascii').strip()
            if self._room_path(value).is_file():
                return value
        except (OSError, UnicodeError, ValueError):
            pass
        # v150.2 and earlier recorded only last *selection*. Existing actual
        # training can be identified more reliably by local telemetry history.
        history = self.workdir / '.kcia-gui' / 'telemetry'
        rooms = self.workdir / '.kcia-gui' / 'rooms'
        if history.is_dir() and rooms.is_dir():
            try:
                existing = [(room.name, room/'manifest.json') for room in rooms.iterdir()
                            if room.is_dir()]
                for log in sorted(history.glob('history-*.jsonl'),
                                  key=lambda item: item.stat().st_mtime_ns, reverse=True):
                    if log.is_file():
                        for room, manifest in existing:
                            if (log.name.startswith('history-' + room + '-')
                                    and manifest.is_file()):
                                return room
            except OSError:
                pass
        return self._last_room()

    def _network_path(self) -> Path:
        return self.workdir / '.kcia-gui' / 'network.json'

    def _signaling_url(self) -> str:
        default = WAN_SIGNALING_URL
        path = self._network_path()
        if path.is_file():
            try:
                saved = json.loads(path.read_text(encoding='utf8'))
                ws = check_signaling_url(saved['ws'])
                # WAN is the GUI launch default across *all* prior versions.
                # Loopback remains available when selected in a running debug
                # session, but old network.json files must never silently
                # switch the next launch back into localhost.
                if ws == LOCAL_DEBUG_SIGNALING_URL:
                    return default
                return ws
            except (OSError, UnicodeError, ValueError, KeyError, TypeError):
                return default
        value = os.environ.get('KCIA_SIGNALING_URL', default)
        try:
            chosen=check_signaling_url(value)
            if chosen==LOCAL_DEBUG_SIGNALING_URL and os.environ.get('KCIA_GUI_LOCAL_DEBUG_DEFAULT')!='1':
                return default
            return chosen
        except ValueError:
            return default

    def configure_network(self, payload: dict) -> dict:
        """Save the public/local signaling URL, with no credentials or room IDs."""
        ws = check_signaling_url(payload.get('ws', ''))
        if self.train.status():
            raise RuntimeError('Disconnect the running training worker before changing the signaling server')
        if not ws.endswith('/ws') or '?' in ws:
            raise ValueError('Use a signaling URL ending in /ws (no query parameters)')
        path = self._network_path()
        with self.lock:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(path.parent, 0o700)
            temporary = path.with_name('.network-' + secrets.token_hex(8))
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                         getattr(os, 'O_NOFOLLOW', 0), 0o600)
            try:
                with os.fdopen(fd, 'w', encoding='utf8') as out:
                    json.dump({'version': 2, 'ws': (WAN_SIGNALING_URL if ws==LOCAL_DEBUG_SIGNALING_URL else ws)}, out)
                    out.write('\n'); out.flush(); os.fsync(out.fileno())
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        return {'ws': ws, 'mode': 'internet' if ws.startswith('wss://') else 'local'}

    def probe_network(self, payload: dict) -> dict:
        """A real HTTP request to the signaling server's public directory."""
        ws = check_signaling_url(payload.get('ws') or self._signaling_url())
        import websockets
        async def handshake():
            async with websockets.connect(ws, user_agent_header="KCIA-WAN-Client/1.0", max_size=65536, open_timeout=6, close_timeout=3) as conn:
                await conn.send(json.dumps({'type':'ping'}))
                reply = json.loads(await asyncio.wait_for(conn.recv(), timeout=6))
                if reply.get('type') != 'pong':
                    raise ConnectionError('Signaling WebSocket ping rejected')
        async def probe_both():
            # The WebSocket ping and HTTP directory probe are independent.
            # Sequential calls can take 12 seconds on poor WAN links, longer
            # than the GUI's RPC timeout, and leave work running behind it.
            _, rooms = await asyncio.gather(
                handshake(), asyncio.to_thread(list_public_rooms, ws, timeout=6))
            return rooms
        rooms = asyncio.run(probe_both())
        return {'connected': True, 'ws': ws, 'public_rooms': len(rooms),
                'mode': 'internet' if ws.startswith('wss://') else 'local'}

    def _training_preferences_path(self):
        return self.workdir / '.kcia-gui' / 'training-preferences.json'

    @staticmethod
    def _validate_training_preferences(payload):
        if not isinstance(payload,dict):
            raise ValueError('training preferences must be an object')
        valid_keys={'publish_mode','local_steps','snapshot_priority',
                    'turn_transport','relay_only','bandit_wire_cost',
                    'partial_loha_fraction','staleness_half_life_events','diloco_inner_steps',
                    'resource_cpu_threads','resource_max_memory_gib',
                    'resource_gpu_fraction','resource_train_minutes',
                    'max_global_delta_rms'}
        required={'publish_mode','local_steps','snapshot_priority','turn_transport','relay_only'}
        if not required.issubset(payload) or set(payload)-valid_keys:
            raise ValueError('training preference keys are invalid or incomplete')
        mode=payload['publish_mode']
        if mode not in ('wan','custom','adaptive'):
            raise ValueError('invalid publish mode')
        steps=payload['local_steps']
        if type(steps) is not int or steps<4 or steps>1024 or steps%4:
            raise ValueError('local_steps must be a multiple of 4 in [4,1024]')
        if payload['snapshot_priority'] not in ('training','snapshot'):
            raise ValueError('invalid snapshot priority')
        if payload['turn_transport'] not in ('auto','tcp','udp'):
            raise ValueError('invalid TURN transport')
        if type(payload['relay_only']) is not bool:
            raise ValueError('relay_only must be boolean')
        cost=payload.get('bandit_wire_cost',.08)
        if not isinstance(cost,(int,float)) or isinstance(cost,bool):
            raise ValueError('bandit_wire_cost must be numeric')
        import math
        if not math.isfinite(cost) or not 0 <= cost <= 10:
            raise ValueError('bandit_wire_cost must be finite in [0,10]')
        frac=payload.get('partial_loha_fraction',1.0)
        if (not isinstance(frac,(float,int)) or isinstance(frac,bool) or
                not math.isfinite(frac) or not 0 < frac <= 1):
            raise ValueError('partial LoHA fraction must be in (0,1]')
        half=payload.get('staleness_half_life_events',0.)
        if (not isinstance(half,(float,int)) or isinstance(half,bool) or
                not math.isfinite(half) or not 0 <= half <= 100000):
            raise ValueError('staleness half-life out of range')
        inner=payload.get('diloco_inner_steps',0)
        if type(inner) is not int or not 0 <= inner <= 8192:
            raise ValueError('DiLoCo-inspired inner steps out of range')
        from .participant_resources import ResourcePolicy
        ResourcePolicy(payload.get('resource_cpu_threads',4),
                       payload.get('resource_max_memory_gib',0.),
                       payload.get('resource_gpu_fraction',.8),
                       0.)
        v=payload.get('max_global_delta_rms',1.)
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<v<=10:
            raise ValueError('max_global_delta_rms must be finite in (0,10]')
        # Normalize legacy finite minute values, but keep schemas that omit
        # this optional field backward compatible. Either way worker gets 0.
        normalized=dict(payload)
        if 'resource_train_minutes' in normalized:
            normalized['resource_train_minutes']=0.
        return normalized

    def training_preferences(self):
        path=self._training_preferences_path()
        defaults={'publish_mode':'wan','local_steps':32,
                  'snapshot_priority':'training','turn_transport':'auto',
                  'partial_loha_fraction':1.0,'staleness_half_life_events':0.,
                  'diloco_inner_steps':0,
                  'relay_only':False, 'resource_cpu_threads':4,
                  'resource_max_memory_gib':0.,'resource_gpu_fraction':.8,
                  'resource_train_minutes':0.,'max_global_delta_rms':1.0}
        if not path.is_file():
            return defaults
        try:
            value=json.loads(path.read_text(encoding='utf8'))
            if value.get('version')!=1:
                return defaults
            return self._validate_training_preferences(value.get('preferences'))
        except (OSError,UnicodeError,ValueError,TypeError,AttributeError):
            return defaults

    def configure_training_preferences(self,payload):
        prefs=self._validate_training_preferences(payload)
        path=self._training_preferences_path()
        with self.lock:
            path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
            os.chmod(path.parent,0o700)
            tmp=path.with_name('.training-'+secrets.token_hex(8))
            fd=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_EXCL|
                       getattr(os,'O_NOFOLLOW',0),0o600)
            try:
                with os.fdopen(fd,'w',encoding='utf8') as out:
                    json.dump({'version':1,'preferences':prefs},out)
                    out.write('\n');out.flush();os.fsync(out.fileno())
                os.replace(tmp,path)
            finally:
                tmp.unlink(missing_ok=True)
        return prefs

    def settings(self):
        return {'last_room':self._last_room(), 'last_training_room':self._last_training_room(), 'room':create_room_id(), 'model':'roneneldan/TinyStories-1M',
                'revision':'77f1b168e219585646439073245fe87e56b3023e', 'task':'causal-lm', 'ws':self._signaling_url(),
                'seed':42,'kind':'loha','rank':16,'initialization':'random',
                'reinit_every':20,'lr':0.0001,'local_steps':32,'max_length':64,
                'publish_mode':'wan','snapshot_priority':'training','turn_transport':'auto',
                  'partial_loha_fraction':1.0,'staleness_half_life_events':0.,
                  'diloco_inner_steps':0,'relay_only':False,
                'resource_cpu_threads':4,'resource_max_memory_gib':0.,'resource_gpu_fraction':.8,
                'resource_train_minutes':0.,'max_global_delta_rms':1.,
                'wide_lora_rank':4,'rounds':0,'push_fanout':2,
                'max_journal_gb':4,'streaming_base':False,'disk_cache_fraction':.6,
                'sources':[{'repo':'roneneldan/TinyStories','revision':'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64','config':None,
                            'split':'__all__','columns':{'text':'text'},'weight':1.0}],
                **self.training_preferences()}

    def save(self, payload: dict):
        """Delegated room configuration; see webview_lifecycle_v110."""
        from .webview_lifecycle_v110 import save_room
        if not isinstance(payload, dict):
            raise TypeError('room settings must be an object')
        if not payload.get('room'):
            if payload.get('prevent_duplicate') is True:
                raise ValueError('GUI model creation requires an explicit room ID')
            payload = {**payload, 'room': create_room_id()}
        result = save_room(self, payload)
        return {**result, 'room': payload['room']}

    def load_room(self, payload: dict):
        room = validate_room(payload['room'])
        ws = check_signaling_url(payload['ws'])
        token = payload.get('token','')
        if not isinstance(token,str) or len(token)>256:
            raise ValueError('room token too large')
        manifest=asyncio.run(fetch_room_manifest(ws,room,token,timeout=8))
        if manifest['version'] != 2:
            raise ValueError('room uses a legacy dataset descriptor (v1)')
        with self.lock:
            self.imported[room]=manifest
        return {'manifest':manifest,'sha256':manifest_digest(manifest), 'warning':
                'Verify the manifest fingerprint with the room creator independently.'}

    def select_model(self, payload):
        """Prefer immutable local descriptors, fetch only on explicit remote selection."""
        room=validate_room(payload.get('room',''))
        path=self._room_path(room)
        if path.is_file():
            m=load_manifest(path)
            # Selecting an idle model restores its historical graph even
            # before launching another worker. Never override an active peer.
            with self.lock:
                if not self.train.status():
                    self._current_room=room
                    self._snapshot_request_file=None
                    self._checkpoint_path=None
                    self._model_storage_path=None
                    logs=self.workdir/'.kcia-gui'/'telemetry'
                    candidates=list(logs.glob('history-'+room+'-*.jsonl')) if logs.is_dir() else []
                    self._telemetry_path=max(candidates,key=lambda p:p.stat().st_mtime_ns) if candidates else None
            self._remember_room(room)
            return {'manifest':m,'sha256':manifest_digest(m),'local':True}
        result=self.load_room(payload)
        result['local']=False
        return result

    def model_compatibility(self,payload):
        """Conservative training eligibility: no false OOM verdicts from heuristics.

        Try local configuration, then public Hub metadata (small, timeout-bound).
        Never download weights, execute model code, or assume custom kernels work.
        """
        from .room_manifest import HF_REPO, DATA_PART
        name=payload.get('model','');revision=payload.get('revision','main')
        if not isinstance(name,str) or not isinstance(revision,str) or not HF_REPO.fullmatch(name) or not DATA_PART.fullmatch(revision):
            return {'status':'unsupported','reason':'Unsupported HF model identifier','parameters':None}
        cfg=None;parameters=None;required_disk=None
        identity_issue=None
        config_identity_verified=False
        try:
            from .hf_config_v83 import load_hf_config, MissingModelTypeError
            config=load_hf_config(name,revision=revision,
                local_files_only=False,trust_remote_code=False)
            cfg=config.to_dict()
            config_identity_verified=True
        except MissingModelTypeError as exc:
            identity_issue=str(exc)
        except (ImportError,ValueError,OSError,RuntimeError,TypeError,KeyError):
            pass
        if identity_issue:
            return {'status':'unsupported','reason':identity_issue,'parameters':None,
                    'diagnostic_command':f'python -m patchlib.cli hf-diagnose --model {name} --revision {revision}'}
        try:
            from huggingface_hub import HfApi
            info=HfApi().model_info(name,revision=revision,timeout=5,files_metadata=True)
            if not cfg and isinstance(getattr(info,'config',None),dict):
                cfg=info.config
            safe=getattr(info,'safetensors',None)
            if safe:
                parameters=int(safe.get('total') if isinstance(safe,dict) else getattr(safe,'total',0)) or None
            sizes=[int(file.size) for file in (getattr(info,'siblings',None) or [])
                if str(getattr(file,'rfilename','')).endswith('.safetensors') and
                getattr(file,'size',None) is not None]
            if sizes:
                required_disk=sum(sizes) # network download+storage, not VRAM allocation.
        except (ImportError,ValueError,OSError,RuntimeError,TypeError,KeyError,ConnectionError,TimeoutError):
            pass
        hidden=layers=vocab=0
        if cfg:
            try:
                hidden=int(cfg.get('hidden_size') or cfg.get('n_embd') or cfg.get('d_model') or 0)
                layers=int(cfg.get('num_hidden_layers') or cfg.get('n_layer') or cfg.get('num_layers') or 0)
                vocab=int(cfg.get('vocab_size') or 0)
                intermediate=int(cfg.get('intermediate_size') or 4*hidden)
                if not parameters and min(hidden,layers,vocab)>0:
                    parameters=int(layers*(4*hidden*hidden+2*hidden*intermediate)+vocab*hidden)
            except (ValueError,TypeError,OverflowError):pass
        # Model Hub `info.config` can be a truncated summary. It is not a
        # substitute for an auditable config.json; never mark it trainable.
        if not config_identity_verified:
            return {'status':'unknown',
                    'reason':'Model type not verified from the actual config.json. '
                             'Run hf-diagnose on the exact model/revision; '
                             'model task and LoHA adapter kind do not identify the base model architecture.',
                    'parameters':parameters}
        if not parameters and not (cfg and hidden and layers):
            return {'status':'unknown','reason':'Cannot verify size or architecture from cached/public metadata. '
                    'Run hf-diagnose for the exact model ID and revision before starting training.',
                    'parameters':None}
        try:
            from .device_planner import detect_device_budget
            dvc=detect_device_budget(directory=str(self.workdir))
        except (ImportError,OSError,RuntimeError,ValueError):
            return {'status':'unknown','reason':'Cannot read device memory/disk budget',
                    'parameters':parameters}
        # Conservative minimum workset; do not use total params as an OOM proxy
        # since v30 can stream supported frozen tensors.
        least_ram=32*1024**2+max(64*1024**2,hidden*hidden*2) if hidden else None
        if least_ram and dvc.available_ram_bytes and least_ram>dvc.available_ram_bytes:
            return {'status':'unavailable','reason':'Insufficient RAM for the minimum layer workset',
                    'parameters':parameters,'min_ram_bytes':least_ram}
        if required_disk and dvc.free_disk_bytes and required_disk>dvc.free_disk_bytes:
            return {'status':'unavailable','reason':'Insufficient free disk for published safetensors files',
                    'parameters':parameters,'min_disk_bytes':required_disk}
        return {'status':'candidate','reason':('Metadata-based estimate; architecture/remote code and kernels require testing'),
            'parameters':parameters,'min_disk_bytes':required_disk}

    def _wan_registration_path(self, room):
        return self._room_path(room).parent / 'wan-registration.json'

    def _read_wan_registration(self, room, ws):
        path=self._wan_registration_path(room)
        try:
            if not ws.startswith('wss://') or path.is_symlink():
                return None
            receipt=json.loads(path.read_text(encoding='utf8'))
            if (type(receipt) is dict and receipt.get('version')==1
                    and receipt.get('room')==room and receipt.get('ws')==ws
                    and type(receipt.get('public')) is bool):
                return receipt
        except (OSError,UnicodeError,ValueError,TypeError):
            pass
        return None

    def _record_wan_registration(self, room, ws, public):
        if not ws.startswith('wss://'):
            return
        path=self._wan_registration_path(room)
        # The room folder is allocated from the validated room-id namespace.
        # Never store tokens or secrets in this receipt.
        with self.lock:
            path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
            temp=path.with_name('.wan-registration-'+secrets.token_hex(8))
            fd=os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_EXCL|
                       getattr(os,'O_NOFOLLOW',0),0o600)
            try:
                with os.fdopen(fd,'w',encoding='utf8') as out:
                    json.dump({'version':1,'room':room,'ws':ws,'public':public,
                               'registered_at':int(time.time())},out)
                    out.write('\n');out.flush();os.fsync(out.fileno())
                os.replace(temp,path)
            finally:
                temp.unlink(missing_ok=True)

    def register_room(self, payload: dict):
        # Explicit network action. Saving a manifest locally remains possible
        # without Mummy online; published metadata is immutable thereafter.
        room=validate_room(payload['room'])
        path=self._room_path(room)
        if not path.is_file():
            raise FileNotFoundError('Save the room settings locally first')
        manifest=load_manifest(path)
        ws=check_signaling_url(payload.get('ws',''))
        is_public=payload.get('room_public',False) is True
        asyncio.run(register_room_manifest(ws,room,manifest,
            publish=is_public,token='',timeout=8))
        self._record_wan_registration(room,ws,is_public)
        return {'registered':True,'room':room,'public':is_public}

    def list_rooms(self, payload: dict):
        # Read-only, bound to the user's chosen signaling host. Run on the
        # pywebview bridge worker thread; no HTTP service runs in this app.
        url = check_signaling_url(payload.get('ws',''))
        return {'rooms': list_public_rooms(url, timeout=5)}

    def upload_code(self, payload: dict):
        from .code_registry import register_base64
        return register_base64(self.workdir/'.kcia-gui'/'codes',payload.get('name'),payload.get('contents'))

    def peer_pt_settings(self, payload: dict):
        """Return this peer's private HF PT references, not public room data."""
        from .room_manifest import validate_hf_sources
        room=validate_room(payload['room'])
        path=self._room_path(room)
        if not path.is_file():
            raise FileNotFoundError('model must be saved before selecting peer datasets')
        with self.lock:
            if room not in self.profiles:
                self.profiles[room]=allocate_profile(path.parent)
            name=self.profiles[room].name
        file=path.parent/('peer-pt-sources-'+name+'.json')
        if not file.is_file():
            return {'sources':[],'mode':'room'}
        if file.is_symlink() or file.stat().st_size>16*1024:
            raise ValueError('unsafe peer dataset settings')
        raw=json.loads(file.read_text(encoding='utf8'))
        return {'sources':validate_hf_sources(raw),'mode':'custom'}

    def peer_dataset_settings(self, payload):
        from .peer_datasets import read, infer_choices, resolve
        from .room_training_v119 import shared_options
        room=validate_room(payload['room'])
        with self.lock:
            manifest=load_manifest(self._room_path(room))
            local=self.mixed_settings({'room':room})
            pt=self.peer_pt_settings({'room':room})
            path=self._room_path(room).parent/('peer-datasets-'+self.profiles[room].name+'.json')
            saved=read(path,room) if path.exists() else {'room':room,'pt_sources':pt['sources'],'choices':infer_choices(manifest,local)}
            shared=shared_options(manifest)
            legacy=bool(local.get('pinned_policy') and shared is None)
            try: effective=resolve(manifest,saved['choices'],local=local) if not legacy else None
            except (ValueError,OSError): effective=None
            return {**saved,'room_pt':manifest['datasets']['sources'],
                    'room_mixed':shared,'effective_mixed':effective,
                    'legacy_mixed':legacy,'task':manifest['model']['architecture']}

    def save_peer_datasets(self, payload):
        from .peer_datasets import validate_pt, resolve
        from .mix_gui_v66 import atomic_json
        if not isinstance(payload,dict) or set(payload)!={'room','pt_sources','choices'}:
            raise ValueError('Invalid private dataset preferences')
        room=validate_room(payload['room'])
        with self.lock:
            manifest=load_manifest(self._room_path(room))
            pt=validate_pt(manifest,payload['pt_sources'])
            local=self.mixed_settings({'room':room})
            if local.get('pinned_policy') and not manifest.get('training') and payload['choices']:
                raise ValueError('Legacy signed mixed room has no portable objective policy; existing settings retained')
            resolve(manifest,payload['choices'],local=local)
            if room not in self.profiles:self.profiles[room]=allocate_profile(self._room_path(room).parent)
            path=self._room_path(room).parent/('peer-datasets-'+self.profiles[room].name+'.json')
            atomic_json(path,{'room':room,'pt_sources':pt,'choices':payload['choices']})
            return self.peer_dataset_settings({'room':room})

    def mixed_settings(self, payload: dict):
        """Return this machine's private datasets/critic selections for a room.

        No local dataset paths are exposed through public room manifests.
        """
        from .mix_gui_v66 import DEFAULT
        room=validate_room(payload['room'])
        folder=self._room_path(room).parent
        if not self._room_path(room).is_file():
            raise FileNotFoundError('Select a locally saved model first')
        with self.lock:
            if room not in self.profiles:
                self.profiles[room]=allocate_profile(folder)
            profile=self.profiles[room]
        config=folder/('mixed-local-'+profile.name+'.json')
        if not config.is_file():
            result=dict(DEFAULT)
        else:
            data=json.loads(config.read_text(encoding='utf8'))
            if not isinstance(data,dict) or data.get('room')!=room or not (set(data)-{'room'}).issubset(DEFAULT):
                raise ValueError('Local mixed training configuration is malformed')
            result={**DEFAULT,**{k:data[k] for k in data if k!='room'}}
            # Older (pre-HF) local settings did not have split keys. Preserve
            # their historic `train` interpretation instead of silently
            # broadening a saved run to validation/test data.
            if 'sft_hf_split' not in data and 'sft_hf_repo' not in data:
                result['sft_hf_split']='train'
            if 'ppo_hf_split' not in data and 'ppo_hf_repo' not in data:
                result['ppo_hf_split']='train'
        manifest=load_manifest(self._room_path(room))
        from .room_training_v119 import shared_options, shared_policy
        shared=shared_options(manifest)
        if shared is not None:
            if not config.is_file():
                result={**result,**shared}
            result['room_training']=manifest['training']
            result['room_reinit_every']=manifest.get('optimization',{}).get('reinit_every',20)
        elif manifest.get('optimization'):
            result['room_reinit_every']=manifest['optimization']['reinit_every']
        else:
            # Legacy rooms without a new v119 manifest field must NOT inherit
            # the v119 new-room default. Use their saved launch pin if one
            # exists, otherwise keep the historical 20-event default.
            from .restart_policy import read_policy
            try:
                launch_pin=read_policy(profile.journal.resolve(),manifest_digest(manifest))
            except (OSError,ValueError,KeyError,TypeError):
                launch_pin=None
            result['room_reinit_every']=(launch_pin['reinit_every'] if launch_pin else 20)
        # This contains only room-wide, nonsecret hyperparameters, never local
        # dataset paths or imported critic checkpoint paths.
        pinned=folder/'mixed-objectives-v66.json'
        # A fresh GUI room with no private selections gets a usable default
        # if the user selects an ordinary HF classifier as the value critic.
        # A saved setting or a pinned legacy room is never silently migrated.
        if not config.is_file() and not pinned.exists():
            result['critic_hf_head_init']='new'
        if pinned.exists():
            policy=json.loads(pinned.read_text(encoding='utf8'))
            if not isinstance(policy,dict) or not isinstance(policy.get('objectives'),list):
                raise ValueError('Pinned mixed objective policy is invalid')
            result['pinned_policy']=policy
        if shared is not None and not pinned.exists():
            result['pinned_policy']=shared_policy(manifest)
        return result

    def start(self, payload: dict):
        """Delegated room training launch; see webview_lifecycle_v110."""
        from .webview_lifecycle_v110 import start_training
        with self.lock:
            if self._full_reset_armed:
                raise RuntimeError('KCIA data reset is scheduled; no training can start')
            return start_training(self, payload, profile_allocator=allocate_profile)

    def switch_training(self, payload: dict):
        """Explicit Start-driven handoff between immutable rooms.

        Normal SIGTERM cleanup must finish before a new trainer can obtain GPU,
        journal or RTC resources. Never SIGKILL a peer with unpublished work.
        Selection and directory browsing alone must not stop training.
        """
        from .webview_lifecycle_v110 import start_training
        if not isinstance(payload, dict):
            raise ValueError('training options must be an object')
        target = validate_room(payload['room'])
        with self.lock:
            if self._full_reset_armed:
                raise RuntimeError('KCIA data reset is scheduled; cannot switch training')
            current = self._current_room
            running = bool(self.train.status())
            if running:
                expected = payload.get('expected_active_room')
                if expected != current:
                    raise RuntimeError('Active worker changed during model switch; refresh status and retry')
                if current == target:
                    raise RuntimeError('The selected model is already training; use Resume')
                if not self._room_path(target).is_file():
                    raise FileNotFoundError('Selected model is not saved locally')
                # This call waits for the trainer's graceful exit. Its 30s
                # timeout leaves the journal intact and never forces a kill.
                self.train.stop(wait=True)
                if self.train.status():
                    raise RuntimeError('Previous worker is still stopping; retry after it exits')
            # The existing launch path pins the new room's OWN journal,
            # genesis, profile, telemetry and checkpoint under its room ID.
            return start_training(self, payload, profile_allocator=allocate_profile)

    def arm_full_reset(self):
        """Allow reset only while all GUI-managed worker processes are idle."""
        with self.lock:
            if self.train.status():
                raise RuntimeError('Disconnect training and wait for the worker to exit before resetting')
            if self._bench_proc is not None and self._bench_proc.poll() is None:
                raise RuntimeError('Stop benchmark before resetting')
            if ((self._eval_proc is not None and self._eval_proc.poll() is None) or
                    (self._live_eval_job is not None and self._live_eval_job.status()['running'])):
                raise RuntimeError('Stop evaluation before resetting')
            self._full_reset_armed = True

    def status(self):
        # Best-effort live telemetry. Do not queue dozens of polls behind a
        # long-running room operation holding self.lock: starving WebView RPC
        # threads makes *every* button seem dead even when training is healthy.
        if not self.lock.acquire(blocking=False):
            # A long model switch can hold the controller lock while the old
            # worker exits. Never report cached `running=True` as live state.
            running=self.train.status()
            proc=self.train.proc
            from .training_health_v15041 import classify_training
            cached={**self._last_gui_status,'busy':True,'running':running,
                    'pid':proc.pid if running and proc else None,
                    'exit_code':proc.returncode if proc and not running else None}
            cached['training_health']=classify_training(
                running=running, exit_code=cached['exit_code'],
                stopping=bool(running and self.train.stop_requested),
                relay_only=bool(running and self._pause_file and self._pause_file.exists()),
                samples=cached.get('telemetry') or (), logs=cached.get('logs') or '')
            return cached
        try:
            running=self.train.status()
            proc=self.train.proc
            from .live_telemetry import recent_samples
            samples=recent_samples(self._telemetry_path,max_samples=32,max_bytes=32*1024)
            result={'running':running,'telemetry':samples,
                    'stopping':bool(running and getattr(self.train,'stop_requested',False)),
                    'relay_only':bool(running and self._pause_file and self._pause_file.exists()),
                    'model_id':self._current_room,
                    'pid':proc.pid if running and proc is not None else None,
                    'exit_code':proc.returncode if proc is not None and not running else None,
                    'checkpoint_file':str(self._checkpoint_path) if self._checkpoint_path else None,
                    'checkpoint_ready':bool(self._checkpoint_path and self._checkpoint_path.is_file()),
                    'model_storage_dir':str(self._model_storage_path) if self._model_storage_path else None,
                    'logs':self.train.tail()}
            from .training_health_v15041 import classify_training
            result['training_health']=classify_training(
                running=running,exit_code=result['exit_code'],
                stopping=result['stopping'],relay_only=result['relay_only'],
                samples=samples,logs=result['logs'])
            self._last_gui_status=result
            return result
        finally:
            self.lock.release()

    def training_history(self, payload: dict):
        """Read a whole-room graph without losing history on profile changes.

        The live worker remains owned by its profile.  This method only reads
        local telemetry and its bounded historical sketch; never a journal.
        """
        if not isinstance(payload, dict):
            raise ValueError('history options required')
        from .live_telemetry import history_samples, ALLOWED_HISTORY_WINDOWS
        requested = payload.get('room')
        if requested is not None:
            requested = validate_room(requested)
            if not self._room_path(requested).is_file():
                raise FileNotFoundError('Requested room is not saved locally')
        with self.lock:
            room = requested or self._current_room
            current = self._telemetry_path if room == self._current_room else None
        window = payload.get('window_seconds', 1800)
        budget = payload.get('max_points', 420)
        if type(window) is not int or window not in ALLOWED_HISTORY_WINDOWS:
            raise ValueError('unsupported history period')
        if type(budget) is not int or not 32 <= budget <= 2400:
            raise ValueError('invalid history point budget')
        paths = []
        if room is not None:
            directory = self.workdir / '.kcia-gui' / 'telemetry'
            try:
                if directory.is_dir():
                    paths = [p for p in directory.glob('history-' + room + '-*.jsonl')
                             if p.is_file() and not p.name.endswith('.archive.jsonl')]
                    # A truncated/removed live tail must not hide the older
                    # archived preview of that same locally saved profile.
                    for archive in directory.glob('history-' + room + '-*.jsonl.archive.jsonl'):
                        if archive.is_file() and not archive.is_symlink():
                            raw = archive.with_name(archive.name.removesuffix('.archive.jsonl'))
                            if raw not in paths:
                                paths.append(raw)
            except OSError:
                pass
        if current is not None and Path(current).is_file() and Path(current) not in paths:
            paths.append(Path(current))
        if len(paths) <= 1:
            path = paths[0] if paths else None
            rows = history_samples(path, window_seconds=window, max_points=budget)
            return {'model_id': room, 'telemetry': rows,
                    'history_sources': len(paths), 'window_seconds': window}
        # Profiles are isolated writers.  Merge their wall-clock ordered
        # samples for the selected room, without pretending that independent
        # profile-local step counters are the same global counter.
        entries = []
        for index, path in enumerate(sorted(paths)):
            rows = history_samples(path, window_seconds=0, max_points=budget)
            for row in rows:
                stamp = row.get('wall_time_epoch')
                if type(stamp) in (int, float) and math.isfinite(float(stamp)):
                    entries.append((float(stamp), index, row))
        if not entries:
            return {'model_id': room, 'telemetry': [],
                    'history_sources': len(paths), 'window_seconds': window}
        entries.sort(key=lambda x: (x[0], x[1], x[2]['steps']))
        latest = entries[-1][0]
        if window:
            entries = [x for x in entries if x[0] >= latest-window]
        if not entries:
            return {'model_id': room, 'telemetry': [],
                    'history_sources': len(paths), 'window_seconds': window}
        if len(entries) > budget:
            entries = [entries[i * (len(entries) - 1) // (budget - 1)]
                       for i in range(budget)]
        # Use elapsed wall time as a monotone graph X coordinate across
        # independent profiles; raw steps reset when profile/peer changes.
        origin = entries[0][0]
        merged = []
        for stamp, _, row in entries:
            sample = dict(row)
            sample['steps'] = round((stamp-origin)*1000) / 1000
            sample['elapsed_s'] = stamp-origin
            merged.append(sample)
        return {'model_id': room, 'telemetry': merged,
                'history_sources': len(paths), 'history_axis': 'elapsed',
                'window_seconds': window}

    def storage_paths(self, payload: dict):
        """Return stable room-owned save locations, not an arbitrary user path."""
        room=validate_room(payload['room'])
        root=self._room_path(room).parent
        return {'checkpoints':str(root/'checkpoints'),
                'models':str(root/'models'),
                'genesis':str(root),
                'latest_checkpoint':str(self._checkpoint_path) if self._checkpoint_path else None}

    def open_storage(self, payload: dict):
        """Open one of three validated local directories in the native file manager."""
        if not isinstance(payload,dict):
            raise ValueError('invalid storage request')
        kind=payload.get('kind')
        if kind not in ('checkpoints','models','genesis'):
            raise ValueError('invalid storage kind')
        paths=self.storage_paths(payload)
        target=Path(paths[kind]).resolve()
        root=(self.workdir/'.kcia-gui'/'rooms').resolve()
        if not target.is_relative_to(root):
            raise PermissionError('storage directory escapes room root')
        target.mkdir(parents=True,exist_ok=True,mode=0o700)
        if sys.platform=='win32':
            os.startfile(str(target))
        elif sys.platform=='darwin':
            subprocess.Popen(['open',str(target)],stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        else:
            opener=shutil.which('xdg-open')
            if not opener:
                raise RuntimeError('xdg-open がありません。保存先: '+str(target))
            subprocess.Popen([opener,str(target)],stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        return {'path':str(target)}

    def copy_logs(self):
        """Copy the recent diagnostic log using a native clipboard command.

        Avoid navigator.clipboard, which is not consistently available to a
        local pywebview page on macOS. No shell interpolation is performed.
        """
        with self.lock:
            content=self.train.tail(max_bytes=2*1024*1024)
        if not content:
            raise ValueError('コピーできる学習ログがありません。')
        if sys.platform=='darwin':
            command=['pbcopy']
        elif sys.platform=='win32':
            command=['clip']
        else:
            command=next((cmd for cmd in (['wl-copy'],['xclip','-selection','clipboard'],['xsel','--clipboard','--input'])
                          if shutil.which(cmd[0])),None)
            if command is None:
                raise RuntimeError('クリップボードツールが見つかりません。ログをファイルへ保存してください。')
        try:
            subprocess.run(command, input=content, text=True, check=True,timeout=5,
                           stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        except (OSError,subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
            raise RuntimeError('クリップボードへのコピーに失敗しました。ログをファイルへ保存してください。') from exc
        return {'chars':len(content)}

    def save_logs(self):
        """Save the full local log to a private diagnostic file with a safe name."""
        with self.lock:
            logfile=self.train.logfile
            if logfile is None or not logfile.is_file():
                raise FileNotFoundError('保存する学習ログがまだありません。')
            output=self.workdir/'.kcia-gui'/'diagnostics'
            output.mkdir(parents=True,exist_ok=True,mode=0o700)
            os.chmod(output,0o700)
            stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            dest=output/f'kcia-{stamp}-{secrets.token_hex(4)}.log'
            fd=os.open(dest,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            try:
                with os.fdopen(fd,'wb') as out,logfile.open('rb') as source:
                    # Snapshot the length once. A live append-only writer may
                    # otherwise keep extending the copy while the GUI lock is held.
                    remaining = os.fstat(source.fileno()).st_size
                    while remaining:
                        chunk = source.read(min(remaining, 256*1024))
                        if not chunk:
                            break
                        out.write(chunk)
                        remaining -= len(chunk)
            except BaseException:
                dest.unlink(missing_ok=True)
                raise
            return {'path':str(dest),'bytes':dest.stat().st_size}

    def pause_training(self):
        """Persist relay-only mode without closing authenticated WebRTC edges."""
        with self.lock:
            if not self.train.status() or self._pause_file is None:
                return {'running':False,'relay_only':False}
            self._pause_file.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
            # Secure, idempotent sentinel. Worker seals any pending local update,
            # continues signed gossip, catch-up and snapshot service.
            fd=os.open(self._pause_file,os.O_CREAT|os.O_WRONLY|getattr(os,'O_NOFOLLOW',0),0o600)
            os.close(fd)
            # Immediately request a learned-weight snapshot after the worker
            # seals local updates. Relay/Gossip remain available throughout.
            if self._snapshot_request_file and not self._snapshot_request_file.exists():
                self._queue_eval_snapshot()
            return {'running':True,'relay_only':True,'save_requested':True}

    def resume_training(self):
        with self.lock:
            if not self.train.status() or self._pause_file is None:
                return {'running':False,'relay_only':False}
            self._pause_file.unlink(missing_ok=True)
            return {'running':True,'relay_only':False}

    def stop(self):
        """Explicit full disconnect; normal UI stop uses pause_training."""
        with self.lock:
            self.train.stop()
            return {'stopping':True}

    def local_models(self, payload=None):
        """Local manifests; a WAN badge requires a real previous WSS registration."""
        base=self.workdir/'.kcia-gui'/'rooms'
        try: ws=check_signaling_url((payload or {}).get('ws') or self._signaling_url())
        except (ValueError,TypeError,AttributeError):ws=self._signaling_url()
        items=[]
        if base.exists():
            # Include the last trained room even with >200 local manifests.
            last_trained=self._last_training_room()
            preferred=self._room_path(last_trained) if last_trained else None
            candidates=([preferred] if preferred is not None and preferred.is_file() else [])
            # glob order is filesystem-dependent. Using the FIRST 200 hid
            # recent rooms and made users create replacements they could not
            # find. Scan metadata only, then retain the most recent 200.
            import heapq
            def _recent_candidates():
                for candidate in base.glob('*/manifest.json'):
                    try:
                        if candidate.is_symlink() or candidate.parent.is_symlink():
                            continue
                        yield (candidate.stat().st_mtime_ns,candidate)
                    except OSError:
                        # Another GUI may be atomically updating this path.
                        continue
            recent=heapq.nlargest(200,_recent_candidates(),key=lambda pair: pair[0])
            candidates += [p for _,p in recent]
            visited=set()
            for candidate in candidates:
                if candidate in visited:continue
                visited.add(candidate)
                try:
                    if candidate.is_symlink() or candidate.parent.is_symlink():continue
                    obj=load_manifest(candidate)
                    if obj['version'] != 2: continue
                    registered=self._read_wan_registration(candidate.parent.name,ws)
                    items.append({'room_id':candidate.parent.name,
                        'wan_registered':registered is not None,
                        'registered_public':bool(registered and registered['public']),
                        'model':obj['model']['id'],
                        'revision':obj['model']['revision'],
                        'task':obj['model']['architecture'],
                        'datasets':[x['repo'] for x in obj['datasets']['sources']],
                        'online':0,'capacity':0,'local':True,
                        'is_training':self.train.status() and self._current_room==candidate.parent.name})
                except (OSError,ValueError,KeyError):continue
        return {'models':items}

    def device_capabilities(self, _payload=None):
        from .device_planner import detect_device_budget
        try:
            d=detect_device_budget(directory=str(self.workdir),memory_fraction=.6)
            import torch
            from .mps_policy_v92 import mps_allowed
            mps_available=bool(torch.backends.mps.is_available()) and mps_allowed()
            accelerator_bytes=d.available_accelerator_bytes
            if mps_available and d.device=='cpu' and not accelerator_bytes:
                # Report the available unified GPU working-set size when
                # auto-selection is explicitly disabled (never add it to RAM).
                try:
                    from .gpu_headroom import mps_headroom
                    accelerator_bytes=min(d.available_ram_bytes,mps_headroom(torch) or 0)
                except (AttributeError,RuntimeError):pass
            return {'device':d.device,'mps_available':mps_available,
                    'cuda_available':bool(torch.cuda.is_available()),
                    'ram_bytes':d.available_ram_bytes,
                    'vram_bytes':accelerator_bytes,
                    'disk_bytes':d.free_disk_bytes,
                    'budget_bytes':d.usable_bytes}
        except (OSError,RuntimeError,ValueError) as e:
            return {'device':'cpu','mps_available':False,'cuda_available':False,
                    'ram_bytes':0,'vram_bytes':0,
                    'disk_bytes':0,'budget_bytes':0,'warning':str(e)}

    def recommend_training(self, payload):
        """Choose local runtime settings without executing downloaded code.

        Never wait on the Hub from the quick-start path. The peer membership
        controller determines cohort size from verified signaling/heartbeats.
        """
        from .auto_policy import estimate_training_policy
        if not isinstance(payload,dict):
            raise ValueError('training plan payload required')
        model=payload.get('model','')
        revision=payload.get('revision','main')
        from .room_manifest import HF_REPO, DATA_PART
        if not isinstance(model,str) or not HF_REPO.fullmatch(model):
            raise ValueError('invalid model repository')
        if not isinstance(revision,str) or not DATA_PART.fullmatch(revision):
            raise ValueError('invalid model revision')
        config=None
        descriptor=None
        room=payload.get('room')
        if isinstance(room,str):
            try:
                path=self._room_path(room)
                descriptor=(load_manifest(path) if path.is_file() else self.imported.get(room))
                if descriptor and descriptor['model']['id']==model and descriptor['model']['revision']==revision:
                    design=descriptor.get('design') or {}
                    if design.get('mode')=='code':config=dict(design['kwargs'])
            except (ValueError,OSError,KeyError):pass
        if not config:
            try:
                from .hf_config_v83 import load_hf_config
                config=load_hf_config(model,revision=revision,
                          local_files_only=True,trust_remote_code=False).to_dict()
            except (ImportError,OSError,KeyError,ValueError,RuntimeError,TypeError):pass
        if not config:
            # Lightweight metadata lookup; this does not import model scripts,
            # execute remote Python or download model weights.
            try:
                from huggingface_hub import HfApi
                info=HfApi().model_info(model,revision=revision,timeout=4)
                if isinstance(getattr(info,'config',None),dict):
                    config=dict(info.config)
            except (ImportError,OSError,KeyError,ValueError,RuntimeError,TypeError,ConnectionError,TimeoutError):pass
        try:
            dev=self.device_capabilities()
        except (OSError,ValueError,RuntimeError):
            dev={}
        from .auto_policy import estimate_adapter_rank
        pinned=(descriptor.get('adapter') if descriptor and
                descriptor['model']['id']==model and
                descriptor['model']['revision']==revision else None)
        kind=pinned['kind'] if pinned else payload.get('kind','loha')
        rank_plan=estimate_adapter_rank(config=config,
                available_ram_bytes=dev.get('ram_bytes') or 0,
                available_vram_bytes=dev.get('vram_bytes') or 0,kind=kind)
        rank=pinned['rank'] if pinned else (32 if kind=='loha' else rank_plan['rank'])
        policy=estimate_training_policy(config=config,
                available_ram_bytes=dev.get('ram_bytes') or 0,
                available_vram_bytes=dev.get('vram_bytes') or 0,
                rank=rank,kind=kind)
        # GUI WAN mode uses model-size-aware publication cadence; 'adaptive'
        # remains the old per-device heuristic for compatibility/debugging.
        from .auto_policy import estimate_wan_publish_cadence
        legacy_steps=policy['local_steps']
        cadence=estimate_wan_publish_cadence(
            config=config,
            adapter_wire_mib=policy['estimated_adapter_wire_mib'])
        policy.update({'local_steps':cadence['local_steps'],
                       'legacy_local_steps':legacy_steps,
                       'estimated_parameters':cadence['estimated_parameters'],
                       'estimated_transfer_seconds':cadence['estimated_transfer_seconds'],
                       'assumed_uplink_mib_s':cadence['assumed_uplink_mib_s'],
                       'reason':cadence['reason']+' '+policy['reason']})
        capacity=rank_plan['rank_capacity']
        policy.update({'rank':rank,'local_physical_rank_estimate':(max(8,min(rank,rank_plan['rank'])) if kind=='loha' else min(rank,rank_plan['rank'])),
                       'local_rank_memory_saving':True,'rank_pinned':bool(pinned),
                       'wide_lora_rank':pinned['wide_lora_rank'] if pinned else 4,
                       'rank_capacity':capacity,
                       'can_train':(rank>=8 if kind=='loha' else capacity is None or capacity>=4),
                       'memory_warning':(kind=='loha' and capacity is not None and capacity<8),
                       'kind':kind,'rank_estimated_wire_bytes':rank_plan['wire_estimate_bytes']})
        return policy

    def preflight_datasets(self, payload):
        """Validate a NEW MODEL draft before the shared descriptor becomes immutable."""
        from .hf_preflight_v15034 import check_pt_sources
        if not isinstance(payload, dict) or not isinstance(payload.get('sources'), list):
            raise TypeError('Expected a Hugging Face dataset source array')
        result = check_pt_sources(payload['sources'])
        if not result['ok']:
            raise ValueError('データセット設定を修正してからモデルを作成してください:\n'
                             + '\n'.join('・' + error for error in result['errors']))
        return result

    def preflight_training(self, payload):
        """Read-only dataset and disk checks before starting an expensive model worker."""
        from .hf_preflight_v15034 import check_pt_sources, check_free_disk
        room = validate_room(payload['room'])
        path = self._room_path(room)
        if not path.is_file():
            raise FileNotFoundError('Save the room before checking training readiness')
        manifest = load_manifest(path)
        pt_sources = payload.get('peer_pt_sources') or manifest['datasets']['sources']
        # Both checks run so the user sees every actionable blocker at once.
        # Match the GUI trainer's actual 512 MiB signed-write reserve.
        # Snapshot exports still require independently verified free space.
        from .disk_budget_v15043 import GUI_MIN_FREE_MIB
        disk = check_free_disk(path.parent, min_free_gib=GUI_MIN_FREE_MIB / 1024)
        datasets = check_pt_sources(pt_sources)
        errors = disk['errors'] + datasets['errors']
        warnings = disk['warnings'] + datasets['warnings']
        if errors:
            raise ValueError('学習開始前の確認で問題が見つかりました:\n' + '\n'.join('・' + x for x in errors))
        return {'ok': True, 'warnings': warnings, 'disk_free_gib': disk['free_gib'],
                'dataset_count': datasets['checked_sources']}

    def inspect_dataset(self, payload):
        """Bounded read-only Hub inspection; never import remote dataset scripts."""
        from .room_manifest import HF_REPO, DATA_PART
        if not isinstance(payload,dict):raise ValueError('invalid inspection payload')
        repo=payload.get('repo','');revision=payload.get('revision','main')
        if not isinstance(repo,str) or not HF_REPO.fullmatch(repo):
            raise ValueError('invalid dataset namespace/repo')
        if not isinstance(revision,str) or not DATA_PART.fullmatch(revision):
            raise ValueError('invalid dataset revision')
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise RuntimeError('Install huggingface_hub to inspect datasets') from exc
        from .hf_preflight_v15034 import dataset_variants
        variants = dataset_variants(repo, revision, api=HfApi())
        return {'repo': repo, 'revision': revision, 'variants': variants, 'available': bool(variants)}

    def pin_mixed_dataset(self, payload):
        """Resolve a Hub dataset ID to a commit and optional config/split metadata.

        Does not download training rows or run repository code.
        """
        if not isinstance(payload,dict):raise ValueError('Invalid Hugging Face dataset selection')
        from .hf_mixed_datasets_v68 import _REPO, _SHA
        repo=payload.get('repo','')
        if not isinstance(repo,str) or not _REPO.fullmatch(repo):
            raise ValueError('Expected organization/dataset repository ID')
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise RuntimeError('Install huggingface_hub for dataset browsing') from exc
        api=HfApi()
        info=api.dataset_info(repo)
        sha=str(getattr(info,'sha','') or '')
        if not _SHA.fullmatch(sha):
            raise ValueError('Hub did not return a valid immutable dataset SHA')
        from .hf_preflight_v15034 import dataset_variants
        variants=[];metadata_warning=''
        try:
            variants=dataset_variants(repo,sha,api=api)
            if not variants:
                metadata_warning='HubのSplit一覧を取得できません。全Splitは選択可能です。個別Splitは必要なら手入力してください。'
        except Exception as exc:
            # The pinned commit stays valid even if Parquet metadata is missing.
            # Report failure; never silently invent a `train` split.
            metadata_warning=f'HubのSplit一覧を取得できません: {type(exc).__name__}: {exc}'
        return {'repo':repo,'revision':sha.lower(),'variants':variants,
                'gated':bool(getattr(info,'gated',False)),
                'metadata_warning':metadata_warning}

    def probe_mixed_dataset(self, payload):
        """Explicit opt-in: validate first streaming row, never download model weights.

        Return field names and selected mapping only, not user data content.
        This is per-peer local configuration; it never changes the room policy.
        """
        from types import SimpleNamespace
        from .hf_mixed_datasets_v68 import source_spec, HFRowCycle
        if not isinstance(payload,dict) or payload.get('role') not in ('sft','ppo'):
            raise ValueError('Expected SFT or PPO dataset role')
        role=payload['role']
        other='response' if role=='sft' else 'reference'
        opts={role+'_hf_'+k:payload.get(k,'') for k in
              ('repo','revision','config','split','prompt_column',other+'_column')}
        opts[role+'_jsonl']=None
        if role=='sft':
            opts['sft_hf_rejected_column']=payload.get('rejected_column') or 'rejected'
            opts['sft_pref_coef']=1.0 if payload.get('require_rejected') is True else 0.0
        else:
            opts['ppo_reward']=payload.get('reward','token_match')
        # source_spec handles repo/SHA/field validation; no trust_remote_code.
        spec=source_spec(SimpleNamespace(**opts),role)
        if spec is None:raise ValueError('Choose a pinned Hub dataset first')
        source=HFRowCycle(spec,role)
        try:
            row=source.peek()
            mode,field_names=source._resolved_mapping
            if (role=='ppo' and payload.get('reward','token_match')!='hf_model'
                    and 'reference' not in row):
                raise ValueError('PPO token_match/exact reward requires a reference column')
            return {'role':role,'repo':spec['repo'],'columns':list(source._last_columns),
                    'mode':mode,'prompt_column':field_names[0] if field_names else 'messages',
                    other+'_column':field_names[1] if field_names else 'messages',
                    'has_reference':bool('reference' in row),'ready':True}
        finally:
            source.close()

    def discover_hub_assets(self, payload):
        """Purpose-filtered Hugging Face candidate discovery (metadata only)."""
        from .hub_discovery_v70 import discover_hub_assets, HubDiscoveryCache
        if not hasattr(self, '_hub_discovery_cache'):
            self._hub_discovery_cache=HubDiscoveryCache()
        return discover_hub_assets(payload,cache=self._hub_discovery_cache)

    def search_reward_models(self, payload):
        """Metadata-only Hub discovery; never download or execute model code."""
        if not isinstance(payload,dict):raise ValueError('Expected search object')
        query=payload.get('query','')
        if not isinstance(query,str) or not 1<=len(query.strip())<=100:
            raise ValueError('Search query must contain 1..100 characters')
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise RuntimeError('Install huggingface_hub for Reward Model search') from exc
        hits=HfApi().list_models(search=query,sort='downloads',limit=15)
        from .reward_model_v67 import _HF_REPO, _SHA
        results=[]
        for m in hits:
            name=str(getattr(m,'id',''))
            if _HF_REPO.fullmatch(name):
                commit=str(getattr(m,'sha','') or '')
                results.append({'id':name,'revision':commit if _SHA.fullmatch(commit) else '',
                                'pipeline':str(getattr(m,'pipeline_tag','') or ''),
                                'gated':bool(getattr(m,'gated',False))})
        return {'models':results}

    def inspect_reward_model(self, payload):
        """Resolve a user's selected repo to an immutable pinned HF revision."""
        if not isinstance(payload,dict):raise ValueError('Expected Reward Model object')
        repo=payload.get('repo','')
        from .reward_model_v67 import _HF_REPO, _SHA
        if not isinstance(repo,str) or not _HF_REPO.fullmatch(repo):
            raise ValueError('Expected organization/repo Hugging Face ID')
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise RuntimeError('Install huggingface_hub for Reward Model inspection') from exc
        m=HfApi().model_info(repo,files_metadata=False)
        commit=str(getattr(m,'sha','') or '')
        if not _SHA.fullmatch(commit):
            raise ValueError('Hub did not provide a valid immutable commit SHA')
        return {'id':repo,'revision':commit.lower(),
                'pipeline':str(getattr(m,'pipeline_tag','') or ''),
                'gated':bool(getattr(m,'gated',False))}

    def search_datasets(self, payload):
        """Bounded public HF Hub search, no arbitrary URL or remote Python."""
        if not isinstance(payload,dict):raise ValueError('dataset search object required')
        query=payload.get('query','')
        if not isinstance(query,str) or len(query)>100:raise ValueError('invalid query')
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise RuntimeError('Install huggingface_hub for online dataset search') from exc
        api=HfApi()
        matches=api.list_datasets(search=query or None,sort='downloads',limit=25)
        return {'datasets':[{'id':item.id,
            'downloads':int(item.downloads or 0),
            'revision':getattr(item,'sha',None) or 'main',
            'gated':bool(getattr(item,'gated',False))}
            for item in matches]}

    def available_checkpoints(self,payload):
        """Locate valid snapshot manifests and report rejected ones without deleting them.

        Sort candidates by modification time, but do not let a corrupt newest
        manifest mask an older valid checkpoint. Inference still rechecks every
        shard's cryptographic digest before any learned weight is used.
        """
        from .shards import read_manifest, shard_map, _blob_path
        import heapq
        import stat
        room=validate_room(payload.get('room',''))
        root=self._room_path(room).parent.resolve()
        descriptor=load_manifest(self._room_path(room))['model']
        collection=root/'checkpoints'
        newest=[]
        if collection.is_dir() and not collection.is_symlink():
            for folder in collection.iterdir():
                if not folder.is_dir() or folder.is_symlink():continue
                for file in folder.glob('*.shards.json'):
                    try:
                        file_stat=file.lstat()
                        if not stat.S_ISREG(file_stat.st_mode) or not file.resolve().is_relative_to(root):continue
                        key=(file_stat.st_mtime_ns,str(file))
                        if len(newest)<512:heapq.heappush(newest,(key,file))
                        elif key>newest[0][0]:heapq.heapreplace(newest,(key,file))
                    except OSError:continue
        from .eval_identity_v15024 import allowed_eval_revisions, require_checkpoint_identity
        result=[];failures=[]
        allowed_cache={}
        # Only within this advisory scan; the EVAL worker verifies all hashes.
        # Bound metadata cache even for 512 invalid candidate manifests.
        checked_shards=set()
        for _,path in sorted(newest,reverse=True):
            try:
                info=read_manifest(path,max_state_bytes=2048*1024**3)
                profile=path.parent.name
                if profile not in allowed_cache:
                    allowed_cache[profile]=allowed_eval_revisions(root,descriptor,profile=profile)
                require_checkpoint_identity(info,descriptor,
                                            allowed_revisions=allowed_cache[profile])
                store=root/'models'/path.parent.name
                if not store.is_dir() or store.is_symlink() or not store.resolve().is_relative_to(root):
                    raise ValueError('snapshot shard store is missing')
                # A manifest alone is not a usable snapshot: verify that all
                # referenced immutable shards are present at their declared size.
                # Full SHA-256 validation is performed during inference restore.
                store_root=store.resolve()
                import itertools
                objects=shard_map(info)
                # Bounded metadata-only probes for very large LLMs. Full
                # SHA-256 verification of *all* objects remains mandatory in
                # the worker at load time, even when this fast scan is sampled.
                if len(objects)>4096:
                    probes=itertools.chain(itertools.islice(objects.items(),2048),
                                           itertools.islice(reversed(objects.items()),2048))
                else:
                    probes=objects.items()
                for digest,size in probes:
                    key=(store_root,digest,size)
                    if key in checked_shards:continue
                    blob=_blob_path(store,digest)
                    blob_stat=blob.lstat()
                    if (not stat.S_ISREG(blob_stat.st_mode) or
                            not blob.resolve().is_relative_to(store_root) or blob_stat.st_size!=size):
                        raise ValueError('missing or incomplete weight shard: '+digest[:12])
                    if len(checked_shards)<16384:
                        checked_shards.add(key)
                result.append({'file':str(path),'store':str(store),'seq':info['seq'],
                               'bytes':info['total_tensor_bytes'],
                               'revision':info['revision'],'tensors':len(info['tensors'])})
                if len(result)>=16:break
            except (OSError,ValueError,KeyError) as exc:
                if len(failures)<5:
                    failures.append({'file':path.name,'reason':str(exc)[:300]})
        return {'checkpoints':result,'invalid':failures}

    def _queue_eval_snapshot(self):
        if not self._snapshot_request_file:
            raise RuntimeError('Snapshot request path is not configured')
        if self._snapshot_request_file.exists():
            return {'requested':True,'pending':True}
        status=self._snapshot_request_file.with_suffix('.status.json')
        # A previous 'saving' status is NOT proof that the corresponding
        # request is still running.  It can be left by an interrupted export,
        # a write failure, or a restarted worker.  A user-initiated retry is
        # harmless: the single training loop serializes requests at a safe
        # step boundary, so a second export cannot overlap the first one.
        # Crucially do NOT unlink an active export's status, as that would
        # hide its result and make the GUI report an idle save.
        try:
            old=json.loads(status.read_text(encoding='utf8'))
            saving=(old.get('state')=='saving' and self.train.status())
        except (OSError,ValueError,AttributeError):
            saving=False
        if not saving:
            # Clear stale status BEFORE making the request visible to the
            # worker, avoiding the original sentinel/status deletion race.
            status.unlink(missing_ok=True)
        try:
            fd=os.open(self._snapshot_request_file,
                       os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
        except FileExistsError:
            # Another window/process created the sentinel just now.
            return {'requested':True,'pending':True}
        with os.fdopen(fd,'wb') as f:
            f.write(b'eval\n')
        return {'requested':True,'pending':bool(saving),
                'path':str(self._checkpoint_path),
                'message':('Checkpoint retry queued behind the active export.' if saving else
                           'Saving learned weights; EVAL will be ready after completion.')}

    def request_eval_snapshot(self,payload):
        """Asynchronous on-demand learned-model export without dropping Gossip."""
        room=validate_room(payload.get('room',''))
        with self.lock:
            if not self.train.status() or self._current_room!=room:
                raise RuntimeError('No active trainer. Start or resume this model, then save weights. '
                                   'A stopped worker cannot export its in-memory state.')
            return self._queue_eval_snapshot()

    def eval_snapshot_status(self,payload):
        room=validate_room(payload.get('room',''))
        with self.lock:
            if room!=self._current_room:
                # Old model's completed checkpoints are still discoverable.
                return {'state':'idle','room':room}
            request=self._snapshot_request_file
            if not request:
                return {'state':'idle','room':room}
            status=request.with_suffix('.status.json')
            try:
                info=json.loads(status.read_text(encoding='utf8'))
                if info.get('state') not in ('saving','complete','error'):
                    raise ValueError('invalid save status')
                if info['state']=='complete':
                    # A worker can change generations or the GUI can restart
                    # while a large export is underway.  The status file's
                    # checkpoint is authoritative for THAT export; the GUI's
                    # mutable current-run path is not.  Never follow a status
                    # path outside the selected room's checkpoint directory.
                    from .eval_checkpoint_recovery_v15023 import validate_saved_checkpoint
                    try:
                        candidate=info.get('checkpoint')
                        if not candidate:
                            raise ValueError('save status did not name a checkpoint')
                        info_valid=validate_saved_checkpoint(
                            self._room_path(room).parent,candidate,
                            load_manifest(self._room_path(room))['model'],
                            verify_hashes=False)
                        info['checkpoint']=info_valid['file']
                    except (OSError,KeyError,ValueError) as exc:
                        older=self.available_checkpoints({'room':room})['checkpoints']
                        if older:
                            return {'state':'complete','room':room,'checkpoint':older[0]['file'],
                                    'warning':'Last export is unusable: '+str(exc)[:300]+
                                    '; showing an earlier checkpoint (full SHA256 checked at inference).'}
                        return {'state':'error','error':'Checkpoint manifest invalid: '+str(exc)[:500]+
                                '。保存要求を再発行できます。原因はTRAININGログのEVAL SNAPSHOT ERRORも確認してください。'}
                if info['state']=='saving':
                    if not self.train.status():
                        return {'state':'error','error':'Worker exited before save completion. Check TRAINING log.'}
                    # A stalled export is still owned by the living worker;
                    # never falsely claim the bytes are already available.
                    age=max(0.,time.time()-float(info.get('timestamp',time.time())))
                    if age>1800:
                        return {'state':'saving','room':room,'warning':
                            'Weight export has been running over 30 minutes. Check TRAINING log for blocked I/O.'}
                return info
            except (OSError,ValueError,TypeError,KeyError):
                if request.exists():
                    if not self.train.status():
                        return {'state':'error','error':'Save request is queued but the trainer has stopped. Resume training to retry.'}
                    return {'state':'queued','room':room}
                return {'state':'idle','room':room}

    def evaluate(self,payload):
        """Run local HF generation, from the *trained checkpoint* by default."""
        from .room_manifest import HF_REPO, DATA_PART
        if not isinstance(payload,dict):raise ValueError('bad evaluation payload')
        room=validate_room(payload.get('room',''))
        manifest=load_manifest(self._room_path(room))
        name=manifest['model']['id'];revision=manifest['model']['revision']
        if not HF_REPO.fullmatch(name) or not DATA_PART.fullmatch(revision):
            raise ValueError('Only Hub-hosted tokenizer/revision IDs are supported')
        if manifest['model']['architecture'] not in ('causal-lm','seq2seq-lm','masked-lm','sequence-classification'):
            raise ValueError('Unsupported evaluation model task')
        mode=payload.get('precision','auto')
        if mode not in ('auto','fp32','fp16','bf16','int8','fp4','nf4','torchao-int4'):
            raise ValueError('unsupported precision')
        prompt=payload.get('prompt','')
        if not isinstance(prompt,str) or len(prompt)>8000:
            raise ValueError('prompt must be 0..8000 characters')
        tokens=payload.get('max_tokens',128)
        if type(tokens) is not int or not 1<=tokens<=512:
            raise ValueError('max_tokens must be 1..512')
        chat_messages=payload.get('messages')
        if chat_messages is not None:
            from .eval_chat import validate_chat_messages
            chat_messages=validate_chat_messages(chat_messages)
            if manifest['model']['architecture'] not in ('causal-lm','seq2seq-lm'):
                raise ValueError('チャット形式には生成型のモデル（Causal LMまたはSeq2Seq）が必要です')
        scope=payload.get('scope','trained')
        if scope not in ('trained','checkpoint','base'):raise ValueError('unsupported inference scope')
        explicit_checkpoint = scope == 'checkpoint'
        if explicit_checkpoint: scope = 'trained'
        options={'model':name,'revision':revision,'manifest':manifest,
                 'precision':mode,'prompt':prompt,'max_tokens':tokens,'scope':scope}
        if chat_messages is not None:options['messages']=chat_messages
        # Prefer the actual resident model even if a saved checkpoint exists.
        # The socket belongs to this GUI's child, never a peer or another room.
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('KCIA is busy with another controller operation; retry EVAL shortly')
        try:
            if self._live_eval_job is not None and self._live_eval_job.status()['running']:
                raise RuntimeError('An inference job is already running')
            if self._eval_proc and self._eval_proc.poll() is None:
                raise RuntimeError('An inference job is already running')
            if scope == 'trained' and not explicit_checkpoint and self.train.status() and self._current_room == room:
                if mode != 'auto':
                    raise ValueError('Live EVAL uses resident precision. Select AUTO or explicitly choose Saved checkpoint.')
                client = self.train.live_eval
                if client is None:
                    raise RuntimeError('Live EVAL channel unavailable. Restart the trainer or explicitly choose Saved checkpoint.')
                if self.train.stop_requested:
                    raise RuntimeError('Trainer is stopping; resume before Live EVAL')
                # Send only inference options, not paths, manifests or code.
                request = {'prompt': prompt, 'max_tokens': tokens, 'precision': mode}
                if chat_messages is not None: request['messages'] = chat_messages
                client.submit(request)
                self._live_eval_job = client
                self._live_eval_room = room
                return {'pid': self.train.proc.pid, 'precision': 'resident',
                        'scope': 'KCIA live effective weights', 'live': True, 'device': 'trainer'}
        finally:
            self.lock.release()
        # On Apple Silicon a training worker and EVAL have separate MPS
        # allocators, but share the same unified GPU memory. Never start a
        # second MPS model during training by default: use CPU inference.
        # Users can opt out explicitly for machines with ample shared memory.
        if (sys.platform=='darwin' and self.train.status() and
                mode in ('auto','fp32','fp16','bf16') and
                os.environ.get('KCIA_EVAL_SHARED_MPS','')!='1'):
            options['device_preference']='cpu'
            if mode in ('fp16','bf16'):
                options['precision']='fp32'
        if scope=='trained':
            discovered=self.available_checkpoints({'room':room})
            saved=discovered['checkpoints']
            if not saved:
                # If the just-completed export is unusable, do not keep
                # auto-requesting it indefinitely and silently burning disk.
                progress=self.eval_snapshot_status({'room':room})
                if progress.get('state') in ('saving','queued'):
                    return {'pending_snapshot':True,'message':'Checkpoint export is in progress'}
                reason=(' 保存エラー: '+str(progress.get('error')) if progress.get('state')=='error' else '')
                rejected=discovered['invalid']
                detail=(' 無効な保存データ: '+rejected[0]['file']+' ('+rejected[0]['reason']+')' if rejected else '')
                raise FileNotFoundError('使用可能な学習済みチェックポイントがありません。学習を開始または再開し、'
                                        '「現在の重みを保存」で再エクスポートしてください。'+reason+detail)
            chosen=saved[0]
            options.update({'checkpoint':chosen['file'],'store':chosen['store'],
                            'checkpoint_revision':chosen['revision'],
                            'checkpoint_room_root':str(self._room_path(room).parent.resolve()),
                            # Metadata discovery is fast but cannot detect a
                            # same-size corrupted shard. EVAL's isolated worker
                            # verifies SHA256 and can use a previous good save.
                            'checkpoint_candidates':[
                                {'checkpoint':item['file'],'store':item['store'],
                                 'checkpoint_revision':item['revision']}
                                for item in saved[:16]]})
        with self.lock:
            if self._eval_proc and self._eval_proc.poll() is None:
                raise RuntimeError('An inference job is already running')
            if self._live_eval_job is not None and self._live_eval_job.status()['running']:
                raise RuntimeError('An inference job is already running')
            if scope == 'trained' and not explicit_checkpoint and self.train.status() and self._current_room == room:
                raise RuntimeError('Trainer started during EVAL selection; retry for live weights')
            self._live_eval_job = None
            self._live_eval_room = None
            root=self.workdir/'.kcia-gui'/'evals'
            root.mkdir(parents=True,exist_ok=True,mode=0o700)
            options['temp_dir']=str(root.resolve())
            self._launch_eval_worker(options)
            self._eval_options=dict(options)
            self._eval_room=room
            self._eval_cpu_retry_attempted=False
            return {'pid':self._eval_proc.pid,'precision':options['precision'],
                    'scope':('KCIA trained effective weights' if scope=='trained' else 'Explicit HF base'),
                    'checkpoint_seq':chosen['seq'] if scope=='trained' else None,
                    'device':options.get('device_preference','auto')}

    def _launch_eval_worker(self,options):
        """Start a fresh isolated worker. Never reuse a consumed request file."""
        root=self.workdir/'.kcia-gui'/'evals'
        root.mkdir(parents=True,exist_ok=True,mode=0o700)
        if self._eval_proc is not None:
            if self._eval_proc.poll() is None:
                raise RuntimeError('previous EVAL worker is still running')
            cleanup_eval_scratch(self._eval_result)
            cap_log(self._eval_log)
        previous_log=self._eval_log
        token=secrets.token_hex(12)
        inp=root/(token+'.input.json');out=root/(token+'.output.json');log=root/(token+'.log')
        fd=os.open(inp,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
        try:
            with os.fdopen(fd,'w',encoding='utf8') as file:
                json.dump(options,file,ensure_ascii=False)
            logfd=os.open(log,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_APPEND|getattr(os,'O_NOFOLLOW',0),0o600)
            with os.fdopen(logfd,'ab') as fh:
                proc=subprocess.Popen([sys.executable,'-m','patchlib.kcia_eval_worker',str(inp),str(out)],
                    cwd=Path(__file__).resolve().parent.parent,stdout=fh,stderr=subprocess.STDOUT,
                    start_new_session=(os.name=='posix'))
        except Exception:
            inp.unlink(missing_ok=True)
            raise
        self._eval_proc=proc;self._eval_result=out;self._eval_log=log
        self._retired_logs.retire(previous_log)

    @staticmethod
    def _is_eval_gpu_oom(result):
        if not isinstance(result,dict) or not result.get('error'):
            return False
        value=str(result['error']).lower()
        return ('out of memory' in value and ('mps' in value or 'cuda' in value))

    def eval_status(self,_payload=None):
        if not self.lock.acquire(blocking=False):
            return {'busy': True, 'running': False, 'done': False}
        try:
            if self._live_eval_job is not None:
                return {**self._live_eval_job.status(), 'room': self._live_eval_room}
            proc=self._eval_proc
            if proc is None:return {'running':False,'done':False}
            code=proc.poll()
            if code is not None:
                cleanup_eval_scratch(self._eval_result)
            result=None
            if code is not None and self._eval_result and self._eval_result.exists():
                try:result=json.loads(self._eval_result.read_text(encoding='utf8'))
                except (OSError,ValueError):result={'error':'inference result unreadable'}
            # MPS/CUDA OOM can be transient when training and inference share
            # VRAM. Retry once in a NEW subprocess on CPU (never skip the shard
            # checks, never switch to HF base, never retry a broken checkpoint).
            # The old subprocess has exited before CPU inference is launched.
            if (code is not None and not self._eval_cpu_retry_attempted and
                    self._eval_options is not None and
                    self._eval_options.get('device_preference','auto')!='cpu' and
                    self._eval_options.get('precision','auto') in ('auto','fp16','bf16','fp32') and
                    self._is_eval_gpu_oom(result)):
                self._eval_cpu_retry_attempted=True
                recovery={**self._eval_options,'device_preference':'cpu','precision':'fp32'}
                try:
                    self._launch_eval_worker(recovery)
                except OSError as exc:
                    result={'error':str(result.get('error'))+'; CPU retry failed: '+str(exc),
                            'hint':'Free CPU RAM or stop training, then retry EVAL.'}
                else:
                    return {'running':True,'done':False,'room':self._eval_room,'retry':'cpu',
                            'message':'GPU memory exhausted; retrying verified EVAL on CPU'}
            # An abrupt kill/import failure may produce logs but no result JSON.
            # Never display such a job as a successful generation.
            if code is not None and result is None:
                result={'error':'Inference worker exited without a result file (exit='+str(code)+')',
                        'hint':'Check the EVAL log and install requirements-eval.txt into the interpreter launching KCIA.'}
            logs=log_tail(self._eval_log,3000)
            cap_log(self._eval_log)
            return {'running':code is None,'done':code is not None,'room':self._eval_room,'exit_code':code,'result':result,'logs':logs,
                    'cpu_retry':self._eval_cpu_retry_attempted}

        finally:
            self.lock.release()

    def cancel_eval(self,_payload=None):
        job = self._live_eval_job
        if job is not None and job.status()['running']:
            job.cancel()
            return {'cancelled':True}
        if not self.lock.acquire(blocking=False):
            return {'cancelled':False, 'busy':True}
        try:
            if self._live_eval_job is not None:
                self._live_eval_job.cancel()
                return {'cancelled':True}
            if self._eval_proc and self._eval_proc.poll() is None:
                self._eval_proc.terminate()
            return {'cancelled':True}
        finally:
            self.lock.release()

    def start_benchmark(self, payload: dict):
        """One local subprocess per GUI. This does not open signaling sockets."""
        with self.lock:
            if self._bench_proc is not None and self._bench_proc.poll() is None:
                raise RuntimeError('benchmark is already running in this GUI')
            if not isinstance(payload,dict):
                raise ValueError('expected benchmark options object')
            def option(name, default, lo, hi):
                value=payload.get(name,default)
                if type(value) is not int or not lo<=value<=hi:
                    raise ValueError(f'{name} must be an integer in {lo}..{hi}')
                return value
            peers=option('peers',4,2,16)
            rounds=option('rounds',5,1,200)
            steps=option('local_steps',2,1,40)
            reinit_every=option('reinit_every',20,0,200)
            model=payload.get('model','tinystories-1m')
            rank=option('rank',16 if model=='tinystories-1m' else 4,2,16)
            dataset=payload.get('dataset','tinystories' if model=='tinystories-1m' else 'auto')
            sequences=option('sequences',2048 if model=='tinystories-1m' else 64,1,8192)
            validation_sequences=option('validation_sequences',1024 if model=='tinystories-1m' else 64,16,8192)
            if model not in ('toy','tinystories-1m') or dataset not in ('auto','builtin','tinystories'):
                raise ValueError('invalid benchmark model or dataset')
            if model=='toy' and dataset!='auto':
                raise ValueError('toy model only supports automatic synthetic data')
            lr=payload.get('lr',1e-4 if model=='tinystories-1m' else 0.003)
            if type(lr) not in (float,int) or not 1e-6 <= lr <= .1:
                raise ValueError('invalid benchmark learning rate')
            initialization=payload.get('initialization','random')
            if initialization not in ('random','pretrained'):
                raise ValueError('invalid benchmark initialization')
            optimizer=payload.get('optimizer','adamw')
            if optimizer not in ('adamw','lora-muon'):
                raise ValueError('invalid benchmark optimizer')
            kind=payload.get('kind','loha')
            if kind not in ('loha','lora'):
                raise ValueError('invalid adapter kind')
            if optimizer=='lora-muon' and kind!='lora':
                raise ValueError('LoRA-Muon requires kind=lora')
            base=self.workdir/'.kcia-gui'/'benchmarks'
            base.mkdir(parents=True,exist_ok=True,mode=0o700)
            os.chmod(base,0o700)
            dest=base/('run-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+secrets.token_hex(4))
            dest.mkdir(mode=0o700)
            logfile=dest/'benchmark.log'
            command=[sys.executable,'-m','patchlib.cli','benchmark-effectiveness',
                     '--peers',str(peers),'--rounds',str(rounds),'--local-steps',str(steps),
                     '--kind',kind,'--optimizer',optimizer,'--rank',str(rank),'--lr',str(lr),
                     '--reinit-every',str(reinit_every),
                     '--model',model,'--dataset',dataset,'--initialization',initialization,
                     '--sequences',str(sequences),'--validation-sequences',str(validation_sequences),
                     '--context','64' if model=='tinystories-1m' else '12',
                     '--output-dir',str(dest)]
            env=os.environ.copy()
            env['OMP_NUM_THREADS']='1'
            env['MKL_NUM_THREADS']='1'
            with logfile.open('ab') as out:
                self._bench_proc=subprocess.Popen(command,cwd=str(Path(__file__).resolve().parent.parent),
                     env=env,stdout=out,stderr=subprocess.STDOUT)
            self._retired_logs.retire(self._bench_log)
            self._bench_log=logfile
            self._bench_output=dest
            return {'pid':self._bench_proc.pid,'output_dir':str(dest)}

    def benchmark_status(self):
        with self.lock:
            proc=self._bench_proc
            if proc is None:
                return {'running':False,'exit_code':None,'logs':'','result':None}
            code=proc.poll()
            logfile=self._bench_log
            logs=log_tail(logfile,5000)
            cap_log(logfile)
            summary=None
            report=self._bench_output/'effectiveness-result.json'
            if code==0 and report.is_file():
                # Report generated by our own fixed command, not a remote payload.
                content=json.loads(report.read_text(encoding='utf8'))
                summary={'loss':content['loss'],'compute':content['compute'],
                         'configuration':content['configuration'],'artifacts':{
                             k:str(self._bench_output/k) for k in
                             ('effectiveness-result.json','effectiveness-trace.csv',
                              'effectiveness-loss.png','effectiveness-time.png') if (self._bench_output/k).exists()},
                         'scope':content['scope']}
            return {'running':code is None,'exit_code':code,'logs':logs,
                    'result':summary,'output_dir':str(self._bench_output)}

    def close(self):
        # Do not release the identity while our training child is still alive.
        with self.lock:
            if self.train.live_eval is not None:
                self.train.live_eval.close()
            if self._eval_proc is not None:
                if self._eval_proc.poll() is None:
                    try:
                        self._eval_proc.terminate()
                        self._eval_proc.wait(timeout=3)
                    except (OSError, subprocess.TimeoutExpired):
                        pass  # Never delete scratch while its worker is alive.
                if self._eval_proc.poll() is not None:
                    cleanup_eval_scratch(self._eval_result)
                    cap_log(self._eval_log)
            if self._bench_proc is not None and self._bench_proc.poll() is None:
                self._bench_proc.terminate()
                try:self._bench_proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._bench_proc.kill();self._bench_proc.wait(timeout=3)
            try:
                # On a multi-hundred-GB checkpoint the detached worker may
                # outlive the 30s UI cleanup budget; do not SIGKILL it. Its
                # EventJournal still owns the exclusive training lock and it
                # continues saving to the durable model store.
                # Closing KCIA shuts down the peer; relay-only mode persists
                # while the window remains open. Checkpoint export is graceful.
                self.train.stop(wait=True)
            except RuntimeError as exc:
                print('KCIA: model checkpoint still being saved by detached worker; '
                      'do not delete its room directory:',exc,file=sys.stderr)
            finally:
                for profile in self.profiles.values():
                    profile.close()
                self.profiles.clear()

