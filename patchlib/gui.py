"""Native Python desktop UI for KCIA (Tkinter, no HTTP listener).

Dataset references are registered with the room, never proxied via Mummy.
All actions invoke fixed Python module commands without a shell.
"""
from __future__ import annotations
import json
import os
import subprocess
import threading
import sys
from pathlib import Path
from urllib.parse import urlsplit

from .room_manifest import make_hf_manifest, manifest_digest
from .roomid import create_room_id, validate_room

ROOT = Path(__file__).resolve().parent.parent


class DesktopController:
    """Testable native app backend. No sockets, web browser or background service."""
    def __init__(self):
        self.proc = None
        self.logfile = None
        self.log_handle = None
        self.stop_requested = False
        self.live_eval = None
        self._windows_stop_file = None

    @staticmethod
    def create_manifest(model: str, revision: str, task: str, sources: list,
                        *, seed: int=42, code_path=None, code_url='') -> dict:
        return make_hf_manifest(model, revision, sources, architecture=task, seed=seed,
                                code_path=Path(code_path) if code_path else None,code_url=code_url)

    @staticmethod
    def save_manifest(path, manifest):
        from .room_manifest import validate_manifest
        validate_manifest(manifest)
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
        return path

    @staticmethod
    def build_command(*,room,model,revision,base,manifest,ws,task,kind,rank,journal,auto_state=False,room_public=False,optimizer='adamw',reinit_every=20,
                      initialization=None,initial_seed=None,lr=1e-4,local_steps=4,max_length=64,
                      wide_lora_rank=4,peers=None,rounds=0,telemetry_file=None,journal_sync="full",push_fanout=2,
                      shard_state_manifest=None,shard_store=None,max_state_gb=32,
                      max_journal_gb=4,streaming_base=False,stream_chunk_mib=8,
                      disk_cache_fraction=.6,pause_file=None,snapshot_request_file=None,
                      sharded_base_manifest=None,sharded_base_store=None,
                      mixed_options=None,mixed_policy=None,critic_state_dir=None,peer_local_objectives=False,
                      device='auto',min_publish_steps=0,snapshot_priority=None,turn_transport=None,relay_only=None,shard_mb=None,
                      auto_model_cadence=False,peer_pt_sources_file=None,
                      bandit_wire_cost=.08,
                      partial_loha_fraction=1.0,staleness_half_life_events=0.0,diloco_inner_steps=0,
                      resource_cpu_threads=4,resource_max_memory_gib=0.,
                      resource_gpu_fraction=.8,resource_train_minutes=0.,
                      max_global_delta_rms=1.0):
        from .room_manifest import load_manifest
        if device not in ('auto','cpu','cuda','mps'):
            raise ValueError('Unsupported local compute device')
        validate_room(room)
        desc=load_manifest(Path(manifest))
        if desc['version'] != 2 or desc['model']['id'] != model or desc['model']['revision'] != revision:
            raise ValueError('selected manifest and local model/revision disagree')
        from .live_initialization import room_initialization
        room_init=room_initialization(desc)
        if bool(sharded_base_manifest) != bool(sharded_base_store):
            raise ValueError('generation sharded base needs manifest AND store')
        if sharded_base_manifest and streaming_base:
            raise ValueError('generation base cannot be combined with streaming base')
        if sharded_base_manifest:
            if base is not None:
                raise ValueError('generation base cannot be combined with old .fstate genesis')
            if auto_state:
                raise ValueError('generation base cannot be automatically initialized')
            from .shards import read_manifest, verify_shards
            meta=read_manifest(Path(sharded_base_manifest),max_state_bytes=max_state_gb*1024**3)
            if meta['model_id']!=model:
                raise ValueError('generation checkpoint model identity differs')
            verify_shards(meta,Path(sharded_base_store))
        if streaming_base:
            if room_init != 'pretrained' or base or auto_state:
                raise ValueError('out-of-core initial weights need pretrained mode, blank .fstate field, no auto-state')
            if not 1<=stream_chunk_mib<=128 or not 0<=disk_cache_fraction<=.85:
                raise ValueError('invalid out-of-core resource budget')
        elif sharded_base_manifest:
            pass
        else:
            if not str(base).strip():
                raise ValueError('初期状態ファイルを指定してください (.fstate)。')
            base = Path(base).expanduser()
            if base.is_dir():
                raise IsADirectoryError('初期状態に指定されたのはフォルダです。.fstate ファイルを指定してください: '+str(base))
            if base.suffix.lower() != '.fstate':
                raise ValueError('初期状態ファイルは .fstate 形式で指定してください: '+str(base))
            if not base.is_file() and not auto_state:
                raise FileNotFoundError('initial .fstate checkpoint not found: '+str(base)+'。state-export コマンドで生成するか、既存ファイルを指定してください。')
        if not ws.startswith(('ws://','wss://')) or len(ws)>512:
            raise ValueError('invalid signaling address')
        p=urlsplit(ws)
        if ws.startswith('ws://') and p.hostname not in ('127.0.0.1','localhost','::1'):
            raise ValueError('remote signaling must use wss://')
        if task not in ('causal-lm','masked-lm','seq2seq-lm','sequence-classification'):
            raise ValueError('HF dataset UI currently supports text tasks only')
        if desc['model']['architecture'] != task:
            raise ValueError('manifest architecture differs from task')
        from .live_initialization import room_initialization
        room_init=room_initialization(desc)
        if initialization is not None and initialization != room_init:
            raise ValueError('初期化方式はルーム定義に固定されています。変更するには新規ルームが必要です。')
        room_seed=desc['datasets']['seed']
        if initial_seed is not None and initial_seed != room_seed:
            raise ValueError('モデル初期化seedはルーム定義と一致する必要があります')
        if not isinstance(lr,(float,int)) or isinstance(lr,bool) or not 1e-7 <= lr <= .1:
            raise ValueError('invalid live learning rate')
        if type(wide_lora_rank) is not int or not 1 <= wide_lora_rank <= 16:
            raise ValueError('wide rank must be 1..16')
        if peers is not None and (type(peers) is not int or not 1 <= peers <= 4096):
            raise ValueError('legacy expected peers must be 1..4096')
        if type(push_fanout) is not int or not 1 <= push_fanout <= 8:
            raise ValueError('push_fanout must be 1..8')
        if type(rounds) is not int or not 0 <= rounds <= 100000:
            raise ValueError('rounds/commit limit must be 0..100000')
        if type(max_journal_gb) is not int or not 0 <= max_journal_gb <= 4096:
            raise ValueError('journal storage budget must be 0..4096 GiB (0 = no cap)')
        if type(max_state_gb) is not int or not 1 <= max_state_gb <= 4096:
            raise ValueError('model export safety budget must be 1..4096 GiB')
        if (shard_state_manifest is None) != (shard_store is None):
            raise ValueError('both checkpoint manifest and model shard store must be given')
        if type(local_steps) is not int or not 1 <= local_steps <= 10000:
            raise ValueError('local_steps must be 1..10000')
        if type(min_publish_steps) is not int or not 0 <= min_publish_steps <= 10000:
            raise ValueError('min_publish_steps must be 0..10000')
        if snapshot_priority not in (None,'training','snapshot'):
            raise ValueError('invalid snapshot_priority')
        if turn_transport not in (None,'auto','tcp','udp'):
            raise ValueError('invalid TURN transport')
        if relay_only is not None and type(relay_only) is not bool:
            raise ValueError('relay_only must be boolean')
        if shard_mb is not None and (type(shard_mb) is not int or not 1 <= shard_mb <= 64):
            raise ValueError('shard_mb must be 1..64')
        import math
        if (isinstance(partial_loha_fraction,bool) or
                not isinstance(partial_loha_fraction,(float,int)) or
                not math.isfinite(partial_loha_fraction) or not 0 < partial_loha_fraction <= 1):
            raise ValueError('partial LoHA fraction must be in (0,1]')
        if (isinstance(staleness_half_life_events,bool) or
                not isinstance(staleness_half_life_events,(float,int)) or
                not math.isfinite(staleness_half_life_events) or not 0 <= staleness_half_life_events <= 100000):
            raise ValueError('staleness half-life must be in [0,100000]')
        if type(diloco_inner_steps) is not int or not 0 <= diloco_inner_steps <= 8192:
            raise ValueError('diloco inner steps must be in [0,8192]')
        if type(max_length) is not int or not 8 <= max_length <= 8192:
            raise ValueError('max_length must be 8..8192')
        if desc.get('adapter',{}).get('target_scope') in ('universal','architecture') and optimizer == 'lora-muon':
            raise ValueError('universal multi-dimensional adapter requires AdamW, not matrix-only LoRA-Muon')
        if optimizer not in ('adamw','lora-muon') or (optimizer=='lora-muon' and kind!='lora'):
            raise ValueError('LoRA-Muon requires LoRA factorization')
        if kind not in ('lora','loha') or rank not in (4,8,16,32,64):
            raise ValueError('invalid adapter settings')
        if journal_sync not in ('full','normal'):
            raise ValueError('journal_sync must be full or normal')
        if type(reinit_every) is not int or not 0 <= reinit_every <= 100000:
            raise ValueError('reinit_every must be 0..100000')
        if not str(journal).endswith('.sqlite3'):
            raise ValueError('journal must be a .sqlite3 path')
        command = [sys.executable,'-m','patchlib.cli','train-live',
                '--room-id',room,'--model',model,'--revision',revision,
                '--hf-task',task,
                '--initialization',room_init,'--initial-seed',str(room_seed),
                '--room-manifest',str(manifest),'--ws',ws,
                '--kind',kind,'--optimizer',optimizer,'--rank',str(rank),
                '--wide-lora-rank',str(wide_lora_rank),
                '--local-loha-rank','auto',
                '--push-fanout',str(push_fanout),
                '--reinit-every',str(reinit_every),
                '--target-scope',(
                    ('gpt_neo_linear' if model=='roneneldan/TinyStories-1M' else 'linear')
                    if optimizer=='lora-muon' else
                    desc.get('adapter',{}).get('target_scope','auto')),
                '--init-style','balanced' if kind=='loha' else 'legacy',
                '--lr',str(0.01 if optimizer=='lora-muon' else lr),
                '--local-steps',str(local_steps),
                '--partial-loha-fraction',str(partial_loha_fraction),
                '--staleness-half-life-events',str(staleness_half_life_events),
                '--diloco-inner-steps',str(diloco_inner_steps),'--max-length',str(max_length),
                '--device',device,
                '--journal',str(journal),'--journal-sync',journal_sync,'--rounds',str(rounds),
                '--working-save-every','10','--durable-every','0',
                # v15043: a 512 MiB journal reserve still protects durable
                # signed writes; full snapshots have independent size checks.
                '--min-free-disk-mib','512',
                '--max-state-gb',str(max_state_gb),'--max-journal-gb',str(max_journal_gb)] + (['--generation-auto-v88'] if 'generation' in desc else []) + (['--shard-state-manifest',str(shard_state_manifest),'--shard-store',str(shard_store),'--shard-mb','16'] if shard_state_manifest is not None else []) + (['--telemetry-file',str(telemetry_file)] if telemetry_file is not None else []) + (['--sharded-base-manifest',str(sharded_base_manifest),
                  '--sharded-base-store',str(sharded_base_store)] if sharded_base_manifest else
                 (['--state-base',str(base)] if not streaming_base else [
                  '--streaming-base','--gradient-checkpointing',
                  '--stream-chunk-mib',str(stream_chunk_mib),
                  '--disk-cache-fraction',str(disk_cache_fraction),
                  '--streaming-scratch-dir',str((Path(shard_store) if shard_store is not None else Path(journal).parent / (Path(journal).stem + '-streaming')) / '.temporary-streaming-pages')])) + (['--auto-state'] if auto_state else []) + (['--swarm-pause-file',str(pause_file)] if pause_file is not None else []) + (['--eval-snapshot-request-file',str(snapshot_request_file)] if snapshot_request_file is not None else []) + (['--room-public'] if room_public else []) + (['--hf-shuffle-buffer',str(int(os.environ['KCIA_HF_SHUFFLE_BUFFER']))] if os.environ.get('KCIA_HF_SHUFFLE_BUFFER','').isdigit() else [])
        if os.environ.get('KCIA_DELTA_FIRST_LIVE')=='1' and 'generation' in desc:
            command += ['--generation-v2-trainer','--generation-v2-delta-first']
        if min_publish_steps:
            command += ['--min-publish-steps',str(min_publish_steps)]
        if not isinstance(bandit_wire_cost,(int,float)) or isinstance(bandit_wire_cost,bool):
            raise ValueError('bandit_wire_cost must be a finite number in [0,10]')
        import math
        if not math.isfinite(bandit_wire_cost) or not 0 <= bandit_wire_cost <= 10:
            raise ValueError('bandit_wire_cost must be in [0,10]')
        from .participant_resources import ResourcePolicy
        ResourcePolicy(resource_cpu_threads,resource_max_memory_gib,
                       resource_gpu_fraction,0.)
        if isinstance(max_global_delta_rms,bool) or not isinstance(max_global_delta_rms,(float,int)) or not math.isfinite(max_global_delta_rms) or not 0 < max_global_delta_rms <= 10:
            raise ValueError('max_global_delta_rms must be in (0,10]')
        command += ['--resource-cpu-threads',str(resource_cpu_threads),
                    '--resource-max-memory-gib',str(resource_max_memory_gib),
                    '--resource-gpu-fraction',str(resource_gpu_fraction),
                    '--resource-train-minutes','0',
                    '--max-global-delta-rms',str(max_global_delta_rms)]
        if auto_model_cadence:
            command += ['--auto-model-cadence','--cost-bandit',
                        '--bandit-wire-cost',str(float(bandit_wire_cost)),
                        '--max-sync-steps',str(max(512,local_steps))]
        if peer_pt_sources_file is not None:
            command += ['--peer-pt-sources-file',str(peer_pt_sources_file)]
        if snapshot_priority is not None:
            command += ['--snapshot-priority',snapshot_priority]
        if turn_transport is not None:
            command += ['--turn-transport',turn_transport]
        if relay_only is not None:
            command += ['--relay-only' if relay_only else '--no-relay-only']
        # Sharded state exports may already specify a size; override rather
        # than adding duplicate CLI options with surprising precedence.
        if shard_mb is not None:
            if '--shard-mb' in command:
                command[command.index('--shard-mb')+1]=str(shard_mb)
            else:
                command += ['--shard-mb',str(shard_mb)]
        # v150.46 opt-in for desktop launches. External volumes only: a
        # local archive of the live full checkpoint increases disk pressure.
        delta_root=os.environ.get('KCIA_LIVE_DELTA_ARCHIVE_DIR','').strip()
        if delta_root:
            archive_path=Path(delta_root).expanduser()
            if archive_path.is_symlink() or not archive_path.is_dir():
                raise ValueError('KCIA_LIVE_DELTA_ARCHIVE_DIR must be an existing non-symlink directory')
            command += ['--live-delta-archive-dir',str(archive_path)]
        if mixed_options and mixed_options.get('enabled'):
            from .mix_gui_v66 import command_options
            command.extend(command_options(mixed_options,state_dir=critic_state_dir))
            if mixed_policy: command.extend(['--mix-policy',str(mixed_policy)])
        if peer_local_objectives: command.append('--peer-local-objectives')
        return command

    def start(self, command, logfile):
        if self.proc is not None and self.proc.poll() is None:
            if not self.stop_requested:
                raise RuntimeError('training is already running')
            # A double-click or an opposite-window join during SIGTERM must
            # never open the same journal twice. Give the departing worker a
            # short grace window to release SQLite/profile/ICE ownership.
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError('previous peer is still stopping; retry after it exits; '
                                   'do not kill the process and lose an unpublished LoHa block') from exc
        if self.live_eval is not None:
            self.live_eval.close()
            self.live_eval = None
        if self.log_handle is not None:
            self.log_handle.close()
            self.log_handle = None
        self.stop_requested = False
        self.logfile=Path(logfile).resolve()
        self.logfile.parent.mkdir(parents=True,exist_ok=True)
        self._cap_disposable_log()
        fd=os.open(self.logfile,os.O_WRONLY|os.O_CREAT|os.O_APPEND|getattr(os,'O_NOFOLLOW',0),0o600)
        self.log_handle=os.fdopen(fd,'ab',buffering=0)
        parent_sock = child_sock = None
        try:
            # Two simultaneous training windows must not starve the WebView.
            # Limits apply to the CHILD only; the UI keeps its own CPU budget.
            env=os.environ.copy()
            # An explicit GUI selection opts the TRAINING CHILD into v92 MPS.
            # The WebView process and other rooms remain in safe CPU mode.
            from .mps_launch_v108 import launch_environment
            env=launch_environment(command,env)
            threads=max(1,min(4,(os.cpu_count() or 4)//4))
            if '--resource-cpu-threads' in command:
                index=command.index('--resource-cpu-threads')
                threads=max(1,min(64,int(command[index+1])))
            if os.environ.get('KCIA_WORKER_THREADS','').isdigit():
                threads=max(1,min(64,int(os.environ['KCIA_WORKER_THREADS'])))
            for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
                         'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
                env[name]=str(threads)
            env.setdefault('TOKENIZERS_PARALLELISM','false')
            # Train workers may detach their process session for clean disk
            # writes, but must NOT continue training after their GUI owner dies.
            env['KCIA_GUI_PARENT_PID'] = str(os.getpid())
            # Give the trainer its own process session on POSIX. Closing the
            # WebView/terminal must not SIGHUP a multi-GB checkpoint export.
            launch_options = {}
            if os.name == 'nt':
                import uuid
                if self._windows_stop_file is not None:
                    self._windows_stop_file.unlink(missing_ok=True)
                self._windows_stop_file = self.logfile.parent / ('.stop-'+uuid.uuid4().hex)
                env['KCIA_GUI_STOP_FILE'] = str(self._windows_stop_file)
                launch_options['creationflags'] = subprocess.CREATE_NO_WINDOW
            env.pop('KCIA_LIVE_EVAL_FD', None)
            if os.name == 'posix' and '--eval-snapshot-request-file' in command:
                import socket
                from .live_eval import LiveEvalClient
                parent_sock, child_sock = socket.socketpair()
                env['KCIA_LIVE_EVAL_FD'] = str(child_sock.fileno())
                launch_options['pass_fds'] = (child_sock.fileno(),)
            self.proc=subprocess.Popen(command,cwd=ROOT,env=env,
                       stdout=self.log_handle,stderr=subprocess.STDOUT,
                       start_new_session=(os.name == 'posix'), **launch_options)
            if parent_sock is not None:
                self.live_eval = LiveEvalClient(parent_sock)
                parent_sock = None
            # Deprioritize heavy worker compared to native Cocoa/WebKit UI.
            if hasattr(os,'setpriority') and hasattr(os,'PRIO_PROCESS'):
                try: os.setpriority(os.PRIO_PROCESS,self.proc.pid,10)
                except (OSError,PermissionError): pass
        except BaseException:
            self.log_handle.close()
            raise
        finally:
            if parent_sock is not None: parent_sock.close()
            if child_sock is not None: child_sock.close()
        return self.proc.pid

    def status(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self, wait=False):
        if self.live_eval is not None:
            self.live_eval.cancel()
        if self.status():
            # Do not emit repeated TERM signals while one cleanup is already
            # under way. This is idempotent under rapid GUI stop/restart clicks.
            if not self.stop_requested:
                if os.name == 'nt':
                    if self._windows_stop_file is None:raise RuntimeError('missing graceful stop channel')
                    self._windows_stop_file.touch(exist_ok=True)
                else:self.proc.terminate()
                self.stop_requested=True
            if wait:
                try:
                    self.proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    # Never silently SIGKILL and discard unpublished training.
                    raise RuntimeError('training has not stopped after 30s; check logs; peer profile remains locked')
        if self.log_handle:
            self.log_handle.flush()
            if not self.status():
                self.log_handle.close()
                self.log_handle = None
                self._cap_disposable_log()

    def _cap_disposable_log(self):
        """Prevent unbounded GUI stderr/stdout logs while child keeps O_APPEND.

        Reset the debug-only log at 32 MiB. Training history and signed events
        are wholly separate. ftruncate keeps the live child's file descriptor
        valid, unlike renaming the file while the child is running.
        """
        from .diagnostic_files import cap_log
        cap_log(self.logfile)

    def tail(self, max_bytes=10000):
        from .diagnostic_files import log_tail
        # Capture the diagnostic tail BEFORE truncation.
        result = log_tail(self.logfile, max_bytes)
        self._cap_disposable_log()
        return result



class FederatedDesktop:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk
        self.tk=tk
        self.ttk=ttk
        self.root=root
        self.ctrl=DesktopController()
        self.imported_manifest=None
        root.title('KCIA — P2P Training')
        root.geometry('900x820')
        try:
            root.configure(bg='#080e0b')
            theme=ttk.Style(root)
            theme.theme_use('clam')
            theme.configure('.',background='#080e0b',foreground='#e5f6ec',font=('Noto Sans JP',11))
            theme.configure('TFrame',background='#080e0b')
            theme.configure('TLabel',background='#080e0b',foreground='#e5f6ec')
            theme.configure('TButton',background='#10b981',foreground='#062016',bordercolor='#10b981')
            theme.map('TButton',background=[('active','#34d399')])
            theme.configure('TEntry',fieldbackground='#0e1b13',foreground='#e5f6ec',insertcolor='#34d399')
            theme.configure('TCombobox',fieldbackground='#0e1b13',foreground='#e5f6ec')
            theme.configure('Treeview',background='#0e1b13',fieldbackground='#0e1b13',foreground='#e5f6ec')
            theme.configure('Treeview.Heading',background='#164630',foreground='#e5f6ec')
        except Exception:
            pass  # older Tk on macOS: do not prevent opening the legacy GUI

        frame=ttk.Frame(root,padding=14)
        frame.pack(fill='both',expand=True)
        self.v={name:tk.StringVar(value=default) for name,default in {
            'room':create_room_id(),'model':'sshleifer/tiny-gpt2',
            'revision':'main','task':'causal-lm',
            'base':'genesis.fstate','ws':'wss://signal.kcia.tech/ws',
            'kind':'loha','rank':'32','journal':'gui-events.sqlite3',
            'manifest':'room-manifest.json','repo':'',
            'config':'','split':'train','dataset_revision':'main',
            'columns':'text=text','weight':'1.0','code':'',
            'code_url':'','seed':'42'}.items()}
        for idx,(name,label) in enumerate([
            ('room','Room ID'),('model','HF model ID'),('revision','Model revision'),
            ('task','Training task'),('base','Initial model state (.fstate)'),
            ('ws','Signaling WebSocket'),('manifest','Room manifest output'),
            ('journal','Local SQLite journal')]):
            ttk.Label(frame,text=label).grid(row=idx,column=0,sticky='w',padx=3,pady=3)
            if name=='task':
                w=ttk.Combobox(frame,textvariable=self.v[name],state='readonly',
                    values=('causal-lm','masked-lm','seq2seq-lm','sequence-classification'))
            else:
                w=ttk.Entry(frame,textvariable=self.v[name])
            w.grid(row=idx,column=1,columnspan=3,sticky='ew',padx=4,pady=3)
            if name=='room':
                ttk.Button(frame,text='New',command=lambda:self.v['room'].set(create_room_id())).grid(row=idx,column=4)
            if name in ('base','manifest'):
                ttk.Button(frame,text='Browse',command=lambda n=name:self.browse(n)).grid(row=idx,column=4)
        frame.grid_columnconfigure(1,weight=2)
        frame.grid_columnconfigure(2,weight=1)
        frame.grid_columnconfigure(3,weight=2)
        row=8
        ttk.Separator(frame,orient='horizontal').grid(row=row,column=0,columnspan=5,sticky='ew',pady=7)
        row+=1
        ttk.Label(frame,text='Hugging Face datasets (stored in the room, streamed at training time)',
                  font=('TkDefaultFont',11,'bold')).grid(row=row,column=0,columnspan=5,sticky='w',pady=5)
        row+=1
        self.tree=ttk.Treeview(frame,columns=('repo','config','split','revision','columns','weight'),show='headings',height=5)
        for col,width in [('repo',190),('config',100),('split',90),('revision',100),('columns',135),('weight',70)]:
            self.tree.heading(col,text=col)
            self.tree.column(col,width=width,stretch=True)
        self.tree.grid(row=row,column=0,columnspan=5,sticky='nsew')
        row+=1
        columns=[('repo','HF repo (org/name)'),('config','Config'),('split','Split'),
                 ('dataset_revision','Revision'),('columns','Columns'),('weight','Weight')]
        for col,(name,title) in enumerate(columns):
            # Draw second dataset editor as compact two-row grid.
            ttk.Label(frame,text=title).grid(row=row,column=col if col<5 else 4,sticky='w') if col<5 else None
        row+=1
        editors=ttk.Frame(frame)
        editors.grid(row=row,column=0,columnspan=5,sticky='ew')
        for col,(name,title) in enumerate(columns):
            ttk.Label(editors,text=title).grid(row=0,column=col,sticky='w')
            ttk.Entry(editors,textvariable=self.v[name],width=(24 if name=='repo' else 15)).grid(row=1,column=col,padx=2,sticky='ew')
        row+=1
        btn=ttk.Frame(frame)
        btn.grid(row=row,column=0,columnspan=5,sticky='w',pady=5)
        ttk.Button(btn,text='Add dataset',command=self.add_dataset).pack(side='left',padx=2)
        ttk.Button(btn,text='Remove selected',command=self.remove_dataset).pack(side='left',padx=2)
        ttk.Button(btn,text='Import collection JSON',command=self.import_sources).pack(side='left',padx=2)
        row+=1
        ttk.Separator(frame,orient='horizontal').grid(row=row,column=0,columnspan=5,sticky='ew',pady=8)
        row+=1
        ttk.Label(frame,text='Optional custom model code (.py or .zip; hash-only registration)').grid(row=row,column=0,columnspan=3,sticky='w')
        ttk.Entry(frame,textvariable=self.v['code']).grid(row=row+1,column=0,columnspan=4,sticky='ew')
        ttk.Button(frame,text='Browse',command=lambda:self.browse('code')).grid(row=row+1,column=4)
        row+=2
        ttk.Label(frame,text='Code HTTPS URL (optional)').grid(row=row,column=0,sticky='w')
        ttk.Entry(frame,textvariable=self.v['code_url']).grid(row=row,column=1,columnspan=4,sticky='ew')
        row+=1
        ttk.Label(frame,text='Adapter').grid(row=row,column=0,sticky='w')
        ttk.Combobox(frame,textvariable=self.v['kind'],values=('loha','lora'),state='readonly',width=10).grid(row=row,column=1,sticky='w')
        ttk.Label(frame,text='Rank').grid(row=row,column=2)
        ttk.Combobox(frame,textvariable=self.v['rank'],values=('4','8','16','32','64'),state='readonly',width=10).grid(row=row,column=3,sticky='w')
        row+=1
        self.state=tk.StringVar(value='Idle — room source collection not yet saved')
        ttk.Label(frame,textvariable=self.state).grid(row=row,column=0,columnspan=5,sticky='w',pady=7)
        row+=1
        btn2=ttk.Frame(frame)
        btn2.grid(row=row,column=0,columnspan=5,sticky='w')
        ttk.Button(btn2,text='Save room',command=self.save_room).pack(side='left',padx=4)
        ttk.Button(btn2,text='Join / load room datasets',command=self.join_room).pack(side='left',padx=4)
        ttk.Button(btn2,text='Start training',command=self.start).pack(side='left',padx=4)
        ttk.Button(btn2,text='Stop',command=self.stop).pack(side='left',padx=4)
        row+=1
        self.console=tk.Text(frame,height=12,wrap='word',state='disabled')
        self.console.grid(row=row,column=0,columnspan=5,sticky='nsew',pady=6)
        frame.grid_rowconfigure(row,weight=1)
        self.root.protocol('WM_DELETE_WINDOW',self.close)
        self.root.after(1000,self.poll)

    def _error(self,exc):
        from tkinter import messagebox
        messagebox.showerror('KCIA',str(exc))

    def browse(self,key):
        from tkinter import filedialog
        val=(filedialog.askopenfilename() if key!='manifest' else
             filedialog.asksaveasfilename(defaultextension='.json'))
        if val:self.v[key].set(val)

    def add_dataset(self):
        try:
            cols=dict(part.strip().split('=',1) for part in self.v['columns'].get().split(',') if part.strip())
            entry={'repo':self.v['repo'].get().strip(),
                   'revision':self.v['dataset_revision'].get().strip(),
                   'config':self.v['config'].get().strip() or None,
                   'split':self.v['split'].get().strip(),
                   'columns':cols,'weight':float(self.v['weight'].get())}
            from .room_manifest import validate_hf_sources
            validate_hf_sources([entry])
            self.tree.insert('', 'end',values=(entry['repo'],entry['config'] or '',entry['split'],
                                               entry['revision'],','.join(f'{k}={v}' for k,v in cols.items()),entry['weight']))
        except Exception as exc:self._error(exc)

    def remove_dataset(self):
        for key in self.tree.selection():self.tree.delete(key)

    def import_sources(self):
        from tkinter import filedialog
        path=filedialog.askopenfilename(filetypes=[('JSON','*.json')])
        if not path:return
        try:
            from .room_manifest import validate_hf_sources
            sources=validate_hf_sources(json.loads(Path(path).read_text(encoding='utf8')))
            for entry in sources:
                self.tree.insert('','end',values=(entry['repo'],entry['config'] or '',entry['split'],entry['revision'],
                    ','.join(f'{k}={v}' for k,v in entry['columns'].items()),entry['weight']))
        except Exception as exc:self._error(exc)

    def sources(self):
        result=[]
        for ident in self.tree.get_children():
            repo,config,split,revision,columns,weight=self.tree.item(ident,'values')
            result.append({'repo':repo,'revision':revision,'config':config or None,'split':split,
                           'columns':dict(p.split('=',1) for p in columns.split(',')), 'weight':float(weight)})
        return result

    def save_room(self):
        try:
            m=self.ctrl.create_manifest(self.v['model'].get().strip(),self.v['revision'].get().strip(),
                self.v['task'].get(),self.sources(),seed=int(self.v['seed'].get()),
                code_path=self.v['code'].get().strip() or None,code_url=self.v['code_url'].get().strip())
            if self.imported_manifest is not None:
                from .room_manifest import manifest_digest
                # Preserve registered code SHA when no local code bundle exists.
                same_data=(m['model']==self.imported_manifest['model'] and
                           m['datasets']==self.imported_manifest['datasets'] and
                           m['code']['source']==self.imported_manifest['code']['source'])
                if same_data and not self.v['code'].get().strip():
                    m=self.imported_manifest
            path=self.ctrl.save_manifest(self.v['manifest'].get(),m)
            self.state.set('Saved '+str(path)+' | SHA-256 '+manifest_digest(m)[:16]+'…')
            return path
        except Exception as exc:self._error(exc);return None

    def join_room(self):
        import asyncio
        from tkinter import messagebox
        room=self.v['room'].get().strip()
        ws=self.v['ws'].get().strip()
        self.state.set('Fetching room metadata (no server-side dataset traffic)…')
        def worker():
            try:
                from .roomid import fetch_room_manifest
                manifest=asyncio.run(fetch_room_manifest(ws,room))
                if manifest['version']!=2:
                    raise ValueError('Room has legacy v1 metadata, not HF dataset collection')
                self.root.after(0,lambda:self.show_room(manifest))
            except Exception as exc:
                message=str(exc)
                self.root.after(0,lambda:self._error(message))
        threading.Thread(target=worker,daemon=True).start()

    def show_room(self, manifest):
        self.v['model'].set(manifest['model']['id'])
        self.v['revision'].set(manifest['model']['revision'])
        self.v['task'].set(manifest['model']['architecture'])
        self.v['seed'].set(str(manifest['datasets']['seed']))
        self.v['code_url'].set(manifest['code']['source'])
        self.v['code'].set('') # never auto-fetch or run remote code
        for ident in self.tree.get_children():self.tree.delete(ident)
        for entry in manifest['datasets']['sources']:
            self.tree.insert('','end',values=(entry['repo'],entry['config'] or '',entry['split'],entry['revision'],
                ','.join(f'{k}={v}' for k,v in entry['columns'].items()),entry['weight']))
        # Save exact server descriptor, including code hash; never recompute it.
        self.imported_manifest=manifest
        path=self.ctrl.save_manifest(self.v['manifest'].get(),manifest)
        self.state.set('Loaded and pinned '+str(path)+'; verify creator out-of-band')

    def start(self):
        manifest=self.save_room()
        if manifest is None:return
        try:
            args=self.ctrl.build_command(room=self.v['room'].get(),model=self.v['model'].get(),
                revision=self.v['revision'].get(),base=self.v['base'].get(),manifest=manifest,
                ws=self.v['ws'].get(),task=self.v['task'].get(),kind=self.v['kind'].get(),
                rank=int(self.v['rank'].get()),journal=self.v['journal'].get())
            pid=self.ctrl.start(args,self.v['journal'].get()+'.gui.log')
            self.state.set(f'Training running (PID {pid})')
        except Exception as exc:self._error(exc)

    def stop(self):
        self.ctrl.stop()
        self.state.set('Stop requested')

    def poll(self):
        if self.ctrl.proc and not self.ctrl.status():
            self.state.set(f'Training stopped (exit {self.ctrl.proc.returncode})')
        logs=self.ctrl.tail()
        if logs:
            self.console.configure(state='normal')
            self.console.delete('1.0','end')
            self.console.insert('end',logs)
            self.console.see('end')
            self.console.configure(state='disabled')
        self.root.after(1500,self.poll)

    def close(self):
        self.ctrl.stop()
        self.root.destroy()


def run_desktop():
    try:
        import tkinter as tk
        root=tk.Tk()
    except Exception as exc:
        raise RuntimeError('Tkinter GUI unavailable. Use desktop Python with Tk support and a display.') from exc
    FederatedDesktop(root)
    root.mainloop()
