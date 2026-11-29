"""Read-only training health classification for desktop status polling.

Process liveness is NOT optimizer progress. A disk/RAM/epoch hold leaves the
peer online to serve signed gossip, but must be visibly distinct from training.
No automatic restart or journal mutation is ever performed here.
"""
from __future__ import annotations

import time

_LABELS = {
    'training': '学習中',
    'waiting': '同期・参加待機中',
    'paused': '一時停止中',
    'disk-pressure': 'ディスク不足で保留中',
    'rss-pressure': 'RAM制限で保留中',
    'mps-pressure': 'MPSメモリ不足で学習保留中',
    'numeric-pressure': 'Qwen数値異常で学習保留中',
    'journal-pressure': '署名付き履歴の世代移行待ち',
    'snapshot-sync': 'スナップショット同期中',
    'swarm-paused': 'スウォーム同期待機中',
}
_RECOVERY_MARKERS = {
    'disk-pressure': 'KCIA DISK PRESSURE RECOVERED',
    'rss-pressure': 'KCIA RSS PRESSURE RECOVERED',
    'mps-pressure': 'KCIA MPS CAPACITY RECOVERED',
    'numeric-pressure': 'KCIA QWEN NUMERIC RETRY',
}
_HOLD_MARKERS = {
    'disk-pressure': 'KCIA DISK PRESSURE HOLD',
    'rss-pressure': 'KCIA RSS PRESSURE HOLD',
    'mps-pressure': 'KCIA MPS CAPACITY HOLD',
    'numeric-pressure': 'KCIA QWEN NUMERIC HOLD',
    'journal-pressure': 'V97 EPOCH PRESSURE HOLD',
    'snapshot-sync': 'SNAPSHOT PRIORITY HOLD',
    'waiting': 'JOIN WAIT:',
}


def classify_training(*, running, exit_code=None, stopping=False,
                      relay_only=False, samples=(), logs='', now=None):
    """Return an explanatory UI status, without inferring a worker shutdown.

    An old logfile line can never override a newer recovery marker. Missing
    telemetry is a warning, not proof of a deadlock: a first MPS step can take
    a long time without an optimizer update.
    """
    if not running:
        if exit_code is None:
            return {'state':'idle','label':'未実行','reason':'','alert':False}
        if ('KCIA RSS CRITICAL:' in logs or
                'KCIA RESOURCE GUARD: unsealed gradients discarded' in logs):
            return {'state':'resource-stop','label':'メモリ不足により安全停止',
                    'reason':'学習履歴は保持されています。RAMとログを確認', 'alert':True}
        if exit_code:
            return {'state':'failed','label':'学習プロセス異常終了',
                    'reason':f'exit code {exit_code} · ログを確認', 'alert':True}
        return {'state':'stopped','label':'学習終了','reason':'','alert':False}
    if stopping:
        return {'state':'stopping','label':'停止処理中','reason':'','alert':False}
    if relay_only:
        return {'state':'relay','label':'学習一時停止・通信継続中',
                'reason':'手動一時停止', 'alert':False}
    now=time.time() if now is None else now
    last=samples[-1] if samples else None
    age=None
    if last is not None and isinstance(last.get('wall_time_epoch'),(int,float)):
        age=max(0.,now-float(last['wall_time_epoch']))
    state=last.get('state','training') if last is not None and age is not None and age<45 else None
    # If the telemetry writer is unable to write (e.g. full disk), a recent
    # diagnostic log line may still explain what is happening.
    if state is None and logs:
        for key, marker in _HOLD_MARKERS.items():
            where=logs.rfind(marker)
            recovered=logs.rfind(_RECOVERY_MARKERS.get(key,'\x00'))
            if where >= 0 and where > recovered:
                state=key
                break
    if state in _LABELS and state!='training':
        reason=('ワーカーは稼働中。学習更新は現在保留されています'
                if state != 'waiting' else '初期同期を待っています')
        if state=='mps-pressure':
            import re
            seen=re.findall(r'KCIA MPS CAPACITY STILL HELD: '
                            r'free_headroom_mib=(\d+) needed_mib=(\d+)',logs)
            if seen:
                available,required=seen[-1]
                reason=(f'MPS空き {available} MiB / 再開基準 {required} MiB。'
                        '学習更新は停止中（WebRTC通信のみ継続）')
        if state=='numeric-pressure':
            import re
            matches=re.findall(r'KCIA QWEN NUMERIC (?:HOLD|STILL HELD):.*?'
                               r'consecutive_failures=(\d+)',logs)
            n=matches[-1] if matches else None
            reason=('NaN/Inf勾配を破棄し、新しいバッチを低頻度で試行。'
                    'optimizer更新なし・署名済み履歴は保持中'
                    + (f'（連続失敗 {n}回）' if n else ''))
        if state=='disk-pressure':
            import re
            matches=re.findall(r'KCIA DISK PRESSURE HOLD:.*?free=(\d+) MiB, '
                               r'required=(\d+) MiB',logs)
            if matches:
                free,required=matches[-1]
                reason=f'空き {free} MiB / 必要 {required} MiB。署名済み履歴は保持中'
        return {'state':state,'label':_LABELS[state],
                'reason':reason,
                'alert':state in ('disk-pressure','rss-pressure','journal-pressure','mps-pressure','numeric-pressure')}
    if age is None or age>=45:
        # Training telemetry is normally written by the trainer event loop;
        # a slow MPS operation can delay it without a dead worker.  Avoid
        # presenting an expensive first Qwen step as a confirmed failure.
        stage=''
        recent=logs[-3000:]
        if 'DATA WAIT stage=data-fetch' in recent:
            stage='データ取得待ちの可能性'
        elif 'DATA WAIT stage=model-step' in recent:
            stage='長いモデル演算中の可能性'
        return {'state':'unresponsive','label':'進捗情報が更新されていません',
                'reason':stage or 'プロセスは存在します。ログ・メモリ状態を確認',
                'alert':True}
    # No progress in recent telemetry: indicate, but do not kill/restart.
    if len(samples)>=2 and state=='training':
        current=int(last.get('steps',0))
        since=last
        for sample in reversed(samples[:-1]):
            if int(sample.get('steps',0)) != current:
                break
            since=sample
        span=float(last.get('wall_time_epoch',now))-float(since.get('wall_time_epoch',now))
        if span>=40:
            # Qwen gradient accumulation and dataset streaming frequently
            # take >40 s/step.  The live log distinguishes an active step
            # from a genuine stall.  Never call that a confirmed deadlock.
            tail=logs[-3000:]
            model_pos=tail.rfind('DATA WAIT stage=model-step')
            data_pos=tail.rfind('DATA WAIT stage=data-fetch')
            if max(model_pos,data_pos)>=0:
                label=('モデル計算中' if model_pos>data_pos else 'データ取得中')
                return {'state':'computing' if model_pos>data_pos else 'data-fetch',
                        'label':label,'reason':'処理時間が長いためoptimizer更新待ち',
                        'alert':False}
            if span<180:
                return {'state':'long-step','label':'長い学習ステップを実行中',
                        'reason':'optimizer更新待ち。3分以上更新がなければ確認します',
                        'alert':False}
            return {'state':'no-progress','label':'進捗なし・確認中',
                    'reason':'3分以上optimizer更新なし。ログとディスク空き容量を確認',
                    'alert':True}
    return {'state':'training','label':'学習中','reason':'','alert':False}
