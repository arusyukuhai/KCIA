"""Fast, read-only Hugging Face split and local disk preflight for GUI training.

No model weights, dataset rows, custom dataset scripts or journals are read or
modified.  In particular, *never* rewrite an immutable shared room descriptor
just to guess a dataset split: the user must choose a valid split explicitly.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from .room_manifest import validate_hf_sources
from .hf_all_splits_v15036 import ALL_SPLITS

GIB = 1024 ** 3



def _dataset_variants_compat(repo, revision, api):
    from importlib.metadata import version

    if int(version("datasets").split(".")[0]) < 4:
        raise RuntimeError("datasets>=4 is required")

    from datasets import (
        get_dataset_config_names,
        get_dataset_split_names,
    )

    info = api.dataset_info(repo, revision=revision)
    pinned_revision = getattr(info, "sha", None)

    if not pinned_revision:
        raise RuntimeError("Dataset revision could not be resolved")

    opts = {"revision": pinned_revision}
    token = getattr(api, "token", None)

    if token is not None:
        opts["token"] = token

    configs = get_dataset_config_names(repo, **opts)
    result = []

    for config in configs:
        splits = get_dataset_split_names(
            repo,
            config_name=config,
            **opts,
        )

        for split in splits:
            result.append({
                "config": config,
                "split": split,
            })

    return result


def dataset_variants(repo: str, revision: str, *, api=None) -> list[dict[str, str]]:
    """Bounded Hub Parquet metadata lookup used by both inspection and preflight."""
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    seen = set()
    result = []
    if not callable(getattr(api, 'list_dataset_parquet_files', None)):
        return _dataset_variants_compat(repo, revision, api)

    try:
        entries=api.list_dataset_parquet_files(repo,revision=revision)
    except TypeError as exc:
        # huggingface_hub 1.x does NOT accept revision= in this method.
        # For pinned older commits, HEAD parquet metadata must not be
        # misrepresented as the requested revision's metadata.
        if 'revision' not in str(exc):
            raise
        if revision != 'main':
            resolved=getattr(api.dataset_info(repo,revision=revision),'sha',None)
            head=getattr(api.dataset_info(repo),'sha',None)
            if not resolved or resolved != head:
                return _dataset_variants_compat(repo, revision, api)
        entries=api.list_dataset_parquet_files(repo)
    for entry in entries:
        config = str(getattr(entry, 'config', '') or '')
        split = str(getattr(entry, 'split', '') or '')
        if not config or not split or len(config) > 120 or len(split) > 120:
            continue
        if (config, split) not in seen:
            seen.add((config, split))
            result.append({'config': config, 'split': split})
        if len(result) >= 64:
            break
    return result


def check_pt_sources(sources: list, *, api=None) -> dict:
    """Check selected config/split against real Hub metadata before model loading.

    A Hub repository with no Parquet metadata cannot be conclusively checked
    this way: warn instead of inventing splits or downloading arbitrary data.
    Fail closed on an API error rather than silently starting an expensive load.
    """
    sources = validate_hf_sources(sources)
    errors, warnings = [], []
    cache = {}
    for source in sources:
        repo, revision = source['repo'], source['revision']
        key = (repo, revision)
        if key not in cache:
            try:
                cache[key] = dataset_variants(repo, revision, api=api)
            except Exception as exc:
                errors.append(f'{repo}: HubのSplit確認に失敗しました ({type(exc).__name__}: {exc})。ネットワーク・認証・Revisionを確認してください。')
                cache[key] = None
        variants = cache[key]
        if variants is None:
            continue
        if not variants:
            warnings.append(f'{repo}: HubのParquetメタデータがなく、Splitの実在は検証できませんでした。')
            continue
        available_configs = sorted({v['config'] for v in variants})
        config = source['config']
        if config is None:
            if len(available_configs) != 1:
                errors.append(f'{repo}: Configが複数あります: {", ".join(available_configs[:12])}。NEW MODELでConfigを指定してください。')
                continue
            config = available_configs[0]
        if config not in available_configs:
            errors.append(f'{repo}: Config {config!r} は存在しません。利用可能: {", ".join(available_configs[:12])}')
            continue
        splits = sorted({v['split'] for v in variants if v['config'] == config})
        if source['split'] != ALL_SPLITS and source['split'] not in splits:
            errors.append(f'{repo} (Config={config}): Split {source["split"]!r} は存在しません。'
                          f' 利用可能: {", ".join(splits[:20])}。既に保存済みの場合はNEW MODELから新規ルームを作成してください。')
    return {'ok': not errors, 'errors': errors, 'warnings': warnings, 'checked_sources': len(sources)}


def check_free_disk(path: Path, *, min_free_gib: float = 1.0, recommended_gib: float = 4.0,
                    usage=None) -> dict:
    """Prevent the 5s DISK PRESSURE HOLD loop before loading any weights."""
    target = Path(path)
    # The room directory already exists for a saved model. A preflight is read-only.
    free = int(usage.free if usage is not None else shutil.disk_usage(target).free)
    available = free / GIB
    errors = []
    warnings = []
    if free < int(min_free_gib * GIB):
        errors.append(f'ディスク空き容量が {available:.2f} GiB しかありません。'
                      f' 学習開始には最低 {min_free_gib:g} GiB の空き容量が必要です。'
                      ' `python kcia.py disk-report` で診断し、他の不要ファイルを移動してください。'
                      ' 署名済みイベントやジャーナルは削除しないでください。')
    elif free < int(recommended_gib * GIB):
        warnings.append(f'ディスク空き容量は {available:.2f} GiB。'
                        f' Qwen級モデルではスナップショット用に約 {recommended_gib:g} GiB 以上の空き容量を推奨します。')
    return {'ok': not errors, 'errors': errors, 'warnings': warnings,
            'free_gib': round(available, 3), 'recommended_gib': recommended_gib}
