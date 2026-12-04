"""KCIA desktop application launcher.

Usage: python kcia.py
       python kcia.py --gui-safe   # native titlebar recovery mode
       python kcia.py reset-local-data [--yes] [--root DIR] [--include-cli-defaults]
       python kcia.py disk-report [--journal PATH]
       python kcia.py disk-reclaim [--journal PATH]
       python kcia.py checkpoint-retention --journal PATH [--quarantine|--restore RUN|--purge RUN]
       python kcia.py online-storage-gc --journal PATH [--sweep]
       python kcia.py gui-shard-gc --journal PATH [--quarantine|--purge RUN|--restore RUN] [--offline-confirmed]
       python kcia.py epoch-delta-reclaim --archive-root DIR
       python kcia.py epoch-delta-candidate-verify --help  # experimental delta-first quorum
       python kcia.py epoch-delta-pack --help  # quorum-verified offline delta archive
       python kcia.py journal-status [--journal PATH] [--manifest PATH]
       python kcia.py mps-smoke
       python kcia.py mps-ppo-smoke
       python kcia.py ppo-doctor [--device cpu|mps]
All legacy CLI commands remain available through python -m patchlib.cli.
"""
if __name__ == '__main__':
    import sys
    if len(sys.argv) == 1 or sys.argv[1] == '--gui-safe':
        from kcia_update import bootstrap, ensure_runtime, INSTALLER_URL
        try:
            ensure_runtime()
        except Exception as exc:
            message = f'KCIA runtime is inconsistent: {exc}\nReinstall KCIA: {INSTALLER_URL}'
            print(message, file=sys.stderr)
            if sys.platform == 'win32':
                import ctypes
                ctypes.windll.user32.MessageBoxW(None, message, 'KCIA runtime error', 0x10)
            raise SystemExit(1)
        from patchlib.storage_location import choose_data_root
        bootstrap(choose_data_root())
    if len(sys.argv) > 1 and sys.argv[1] == 'update':
        from kcia_update import cli
        raise SystemExit(cli(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] in (
            'epoch-delta-candidate-verify','epoch-delta-candidate-hydrate',
            'epoch-delta-candidate-reclaim'):
        from patchlib.epoch_delta_candidate_cli_v15047 import main as candidate_main
        raise SystemExit(candidate_main(sys.argv[1],sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] in (
            'epoch-delta-pack','epoch-delta-verify','epoch-delta-hydrate'):
        from patchlib.epoch_delta_cli_v15045 import main as delta_main
        raise SystemExit(delta_main(sys.argv[1],sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == 'epoch-delta-reclaim':
        import argparse
        import json
        parser=argparse.ArgumentParser(description='Reclaim only abandoned live-delta staging files, never certified checkpoint data')
        parser.add_argument('--archive-root',required=True)
        args=parser.parse_args(sys.argv[2:])
        from patchlib.epoch_delta_archive_v15045 import reclaim_abandoned_delta_builds
        count,reclaimed=reclaim_abandoned_delta_builds(args.archive_root)
        print(json.dumps({'abandoned_stages':count,'reclaimed_bytes':reclaimed},sort_keys=True))
        raise SystemExit(0)
    if len(sys.argv) > 1 and sys.argv[1] == 'checkpoint-retention':
        import argparse
        import json
        p=argparse.ArgumentParser(description='v150.59: offline staged GUI checkpoint retention; preview is read-only')
        p.add_argument('--journal',required=True)
        p.add_argument('--keep-latest',type=int,default=3)
        p.add_argument('--min-age-hours',type=int,default=1)
        ops=p.add_mutually_exclusive_group()
        ops.add_argument('--quarantine',action='store_true',help='stage old manifests and exclusive shards, no space freed')
        ops.add_argument('--restore',metavar='RUN_ID',help='return staged files to canonical positions')
        ops.add_argument('--purge',metavar='RUN_ID',help='irreversibly remove quarantined files')
        p.add_argument('--offline-confirmed',action='store_true',help='all KCIA trainer, GUI, EVAL and external shard users are stopped')
        p.add_argument('--backup-verified',action='store_true',help='I verified an independent external recovery backup')
        a=p.parse_args(sys.argv[2:])
        from patchlib.checkpoint_retention_v15059 import preview,stage,restore,purge
        if a.quarantine:
            out=stage(a.journal,keep_latest=a.keep_latest,min_age_hours=a.min_age_hours,
                      offline_confirmed=a.offline_confirmed)
        elif a.restore:
            out=restore(a.journal,a.restore,offline_confirmed=a.offline_confirmed)
        elif a.purge:
            out=purge(a.journal,a.purge,offline_confirmed=a.offline_confirmed,
                      backup_verified=a.backup_verified)
        else:
            out=preview(a.journal,keep_latest=a.keep_latest,min_age_hours=a.min_age_hours)
        print(json.dumps(out,ensure_ascii=False,sort_keys=True,indent=2))
        raise SystemExit(0)
    if len(sys.argv) > 1 and sys.argv[1] == 'online-storage-gc':
        import argparse
        import json
        parser=argparse.ArgumentParser(
            description='v150.58: epoch-aware preview or bounded, cooperative online GUI shard GC')
        parser.add_argument('--journal',required=True)
        parser.add_argument('--sweep',action='store_true',
            help='Explicitly reclaim provably unreferenced, old, exclusive GUI blobs')
        parser.add_argument('--min-age-hours',type=int,default=24,
            help='Oldest permissible object age; minimum 1 hour')
        parser.add_argument('--max-mib',type=int,default=128,
            help='Maximum logical payload reclaimed; 1..512 MiB per invocation')
        args=parser.parse_args(sys.argv[2:])
        from patchlib.online_storage_gc_v15057 import sweep
        result=sweep(args.journal,dry_run=not args.sweep,
                     min_age_seconds=args.min_age_hours*3600,
                     max_bytes=args.max_mib*1024**2)
        print(json.dumps(result,sort_keys=True,ensure_ascii=False,indent=2))
        raise SystemExit(0)
    if len(sys.argv) > 1 and sys.argv[1] == 'gui-shard-gc':
        import argparse
        parser=argparse.ArgumentParser(
            description='Offline GUI model-object mark/quarantine/sweep; default is read-only.')
        parser.add_argument('--journal',required=True,
            help='GUI profile events.sqlite3, e.g. rooms/<room>/peers/<peer>/events.sqlite3')
        action=parser.add_mutually_exclusive_group()
        action.add_argument('--quarantine',action='store_true',
            help='Move verified, unreferenced exclusive GUI shards into recoverable quarantine')
        action.add_argument('--purge',metavar='RUN_ID',
            help='Permanently remove still-unreferenced shards from an existing quarantine run')
        action.add_argument('--restore',metavar='RUN_ID',
            help='Restore all remaining quarantined blobs to their canonical content addresses')
        parser.add_argument('--offline-confirmed',action='store_true',
            help='I have fully stopped KCIA GUI, EVAL and training processes')
        args=parser.parse_args(sys.argv[2:])
        from patchlib.gui_shard_gc_v15053 import (
            preview,stage,purge,restore,format_result)
        if args.quarantine:
            result=stage(args.journal,offline_confirmed=args.offline_confirmed)
        elif args.purge:
            result=purge(args.journal,args.purge,
                         offline_confirmed=args.offline_confirmed)
        elif args.restore:
            result=restore(args.journal,args.restore,
                           offline_confirmed=args.offline_confirmed)
        else:
            result=preview(args.journal)
        print(format_result(result),flush=True)
        raise SystemExit(0)
    if len(sys.argv) > 1 and sys.argv[1] in ('disk-report','disk-reclaim'):
        requested = sys.argv[1]
        import argparse
        parser = argparse.ArgumentParser(description=('Read-only KCIA disk usage report' if requested == 'disk-report' else 'Safely reclaim disposable KCIA caches after stopping training'))
        parser.add_argument('--journal', default='elastic-events.sqlite3')
        args = parser.parse_args(sys.argv[2:])
        from patchlib.disk_health_v86 import report, reclaim
        (report if requested == 'disk-report' else reclaim)(args.journal)
        raise SystemExit(0)
    if len(sys.argv) > 1 and sys.argv[1] == 'journal-status':
        import argparse
        parser = argparse.ArgumentParser(description='Read-only certified epoch / journal diagnostic')
        parser.add_argument('--journal', default='elastic-events.sqlite3')
        parser.add_argument('--manifest')
        args = parser.parse_args(sys.argv[2:])
        from patchlib.journal_recovery_status_v89 import report
        report(args.journal,args.manifest)
        raise SystemExit(0)
    if len(sys.argv) > 1 and sys.argv[1] == 'mps-smoke':
        from patchlib.mps_smoke_v92 import main as probe_main
        raise SystemExit(probe_main())
    if len(sys.argv) > 1 and sys.argv[1] == 'mps-ppo-smoke':
        from patchlib.mps_ppo_smoke_v108 import main as probe_ppo_main
        raise SystemExit(probe_ppo_main())
    if len(sys.argv) > 1 and sys.argv[1] == 'ppo-doctor':
        from patchlib.ppo_doctor_v103 import main as doctor_main
        raise SystemExit(doctor_main(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == 'reset-local-data':
        from patchlib.reset_local_data import main as reset_main
        raise SystemExit(reset_main(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == '--gui-safe':
        import os
        os.environ['KCIA_GUI_SAFE'] = '1'
    from patchlib.webview_gui import run_webview
    run_webview()
