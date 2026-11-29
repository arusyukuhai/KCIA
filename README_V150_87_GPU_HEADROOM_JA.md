# v150.87 GPU headroom static audit

- MPSの予算推定ではテンソル割当量ではなくMetal driver割当量を使用。計測不能時は追加予算を保守的に扱う。
- MPS causal PTのみ、勾配蓄積が空の境界で384 MiB未満のheadroomを10秒以上離れた2観測で検出するとローカルcontext上限を75%へ短縮（下限128、変更間隔60秒）。既に128未満なら増やさない。KCIA_MPS_PROACTIVE_CONTEXT=offで無効化。自動拡大は追加していない。既存OOM復旧は維持。
- DiskWeightCacheの新規割当に直前の予算とdtype変換用領域を考慮。MPS OOMだけをタイル経路へのフォールバック対象に追加。既存cache hitは追加割当なし。固定上限は維持。
- CUDAの明示GPU番号をallocator fractionとメモリ診断に反映。
- 通信・署名・Journal・Checkpoint形式に変更なし。

静的監査。新規pytestケースは未実行。学習、推論、実機、性能試験は未実施。headroomは観測値でありOOM回避を保証しない。コンテキスト短縮は学習に使用するトークンを減らす。キャッシュ追加の制限は演算速度を落とす可能性がある。全プロセス共通のGPUメモリ予約機構ではない。
