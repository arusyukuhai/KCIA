# KCIA v150.82 — データパイプライン静的監査

v150.81からの差分。学習・推論・pytest・WAN試験は未実施。

- ローカルJSONLで `json` が条件付きローカル変数だったため、通常の分類/Seq2Seq経路で未定義になる問題を修正。
- ローカルとHubのSeq2Seq教師ラベルをIDではなくターゲットのattention maskでマスクし、EOS=PADでも本物のEOSを保持。標準HF tokenizerのattention_maskが必要。
- ローカルテキスト/JSONLの全ファイル文字列とsplitlinesの一時リストを省略。従来のシャッフル用全行リストは維持（完全ストリーミング化ではない）。テキスト行区切りはPythonのファイル行単位。
- CPUバッチの有効な次トークン教師検証をデバイス転送前に実行。PT係数0の場合はPTの入力転送を省略。GPU上で入力が生成される場合は同期削減の対象外。
- PT先読み終了時に、待機中のiteratorを安全に閉じ、実行中のnext()は所有ワーカーで完了後に閉じる。ブロック中のHTTPを強制終了しない。
- SFT/RL先読みでpeek/nextを直列化し、終了時にpeekとキューを破棄。producerの最終処理でも排出し、closeとの競合を抑止。
- HF PTに渡されたiterableを一度iter()へ正規化。

通信形式・署名・Journal/Checkpointのスキーマは変更していない。EOSの教師ラベル修正で対象モデルの学習信号は意図的に変わる。CUDA pinned memoryや専用転送stream、混合学習のtokenizer先読みは未導入。7件の回帰テストケースは作成のみ。既存の全体テストの失敗は未解消。
