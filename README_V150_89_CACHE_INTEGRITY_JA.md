# KCIA v150.89 キャッシュ整合性の静的監査

基準: v150.88。学習・推論・pytestは今回実行していない。

- FrozenDelta は不変のリモート因子だけでなく copy_ で更新される continual Anchor にも使われる。展開済み LoHA 因子を元テンソルの参照同一性と PyTorch mutation version に結び付ける。変更時に破棄・再展開し、version を持たない inference tensor は永続キャッシュしない。
- Live Eval の inference_mode 内で初回キャッシュを生成しても、後続の backward で使える通常テンソルとして作る。dtype/device 変換の前に展開キャッシュを解放。予算はキャッシュテンソルオブジェクトの寿命に応じて返却する。これはアロケータや autograd の全ストレージの厳密な上限ではない。
- キャッシュヒットの通常経路ではグローバルの構築ロックを取らない。モデル書き換えは従来どおり adapter.lock と静止境界で直列化する必要がある。非協調的な .data / 外部 mmap 書き込みは検出対象外。
- ZIP / sharded の通常・effective state 復元では、ベース書き換え前に共有 GPU 重みキャッシュを一度だけ無効化する。既に materialized なグループでも旧キャッシュを残さない。署名形式・保存形式・Journal schema に変更なし。
- 新規回帰テストは 9 ケース（未実行）。実際の CUDA/MPS、学習結果、性能、再接続および部分更新からの rollback は未検証。旧キャッシュの再構築は追加演算を伴う。以前の誤ったキャッシュを使用した学習履歴自体を修復するものではない。
