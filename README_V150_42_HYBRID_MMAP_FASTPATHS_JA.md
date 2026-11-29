# KCIA v150.42 — LoHAハイブリッド積、ディスクマップ・モーメント再利用

## 変更内容

1. `patchlib/core.py`: LoHAの出力次元が非常に大きい場合、出力側のKhatri-Rao因子を密に展開するのを避け、入力側のみ最大8 MiBの小さな展開とGEMMで処理します。入力側が巨大な場合は従来の完全因子化einsumに戻ります。`transposed=True`にも対応します。LoHA rank、モデル重み、署名形式は変更しません。
2. `patchlib/layer_offload.py`: 長いシーケンスや巨大な出力層を持つディスクオフロードLoHAの計算で、上記ハイブリッド演算を利用。出力側の巨大なrank²テンソルは生成しません。CPU重みファイルに対して最大64件のパス/形状/型/ファイル識別情報によるLRU mmapキャッシュを追加し、繰り返しmapするコストを削減しました。ファイル交換時はinode等の識別情報で別物と判定します。モデルワークスペース破棄時にキャッシュもクリアします。Windowsではファイル削除の互換性を優先し既定でオフ、`KCIA_CPU_MMAP_CACHE=1`でオプトイン。Mac/Linuxで問題がある場合は `KCIA_CPU_MMAP_CACHE=0` で無効化できます。
3. `patchlib/disk_adamw.py`: 同じoptimizerインスタンスで、各学習ステップごとのAdamW m/vファイルの再オープン・再マッピングを廃止。ファイル自体は従来のディスク保持のままで、計算結果・保存形式は変更しません。
4. `patchlib/live_disk_optimizer_v59.py`: 復元時の `os.replace` 前にm/vマッピングを破棄し、復元後の書き込みが旧inodeへ行われる危険を防止します。終了時もWindowsのファイルハンドル問題を避けるため破棄します。

## CPUマイクロベンチマーク

測定スクリプト: `PYTHONPATH=. python tests/benchmark_v15042_fastpaths.py`

本実行環境のPyTorch CPU・2スレッド、中央値（繰り返し計測）:

| 処理単体 | 従来 | v150.42 | 比率 |
|---|---:|---:|---:|
| LoHA 512トークン、2048→4096 | 3.384 ms | 3.211 ms | 1.05倍 |
| LoHA 8トークン、128→150000 | 19.866 ms | 16.953 ms | 1.17倍 |
| ファイル重みマッピングの再利用（256×256） | 5.8 μs | 2.6 μs | 2.20倍 |
| ディスクAdamW 40小型因子の更新 | 3.556 ms | 0.944 ms | 3.77倍 |

上記は**部品単体**のCPUベンチで、Qwen3.5全体の訓練やEVALの生成速度が同じだけ向上することは意味しません。MPS/CUDA上の実測は行っていません。測定結果はOSやCPU・ディスクによって変化します。CPU mmapキャッシュはディスクオフロード中の学習・推論経路に効果があり、独立したEVALスナップショット復元には直接作用しません。

## 既存ルームとの互換性

通信/署名/チェックポイント形式・optimizer stepカウンター・moments・LoHA physical rank（8以上）・NEW MODEL/Split UI・停止状態表示は不変更。新規ルーム不要。通常のメモリ上AdamWは変更しません。

## テストの限界

- 回帰テストにCPU上での値・勾配一致、転置、巨大出力、ファイル交換後のmapping切替、AdamW対照・再開のテストを追加。
- **v150.41にも存在する既存テスト2件の失敗**: `test_real_elastic_train_live_with_disk_moments` はテストのSimpleNamespaceに `target_scope` がなく起動前に停止、`test_main_entrypoints_still_delegate_without_network_start` はmockが要求する応答と現行WebviewControllerの追加 `room` フィールドが不一致。両件はv150.41でも同様に失敗します。
- Mac MPS、Windows、実機Qwenの長期学習・実際のEVAL end-to-end速度は未検証。
