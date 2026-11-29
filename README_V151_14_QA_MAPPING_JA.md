# KCIA v151.14 — Hub QA 列マッピング修正

PPO/GRPO/SFT の Hub データセットで、既定の prompt/reference または prompt/response が存在しない場合、question/answers、prompt/answers、query/answers を既知の候補として追加。候補が複数の場合や明示設定が無効な場合は従来通りエラー。answers の文字列、文字列配列、text/answer/content/response の単一明確なフィールドを持つ辞書とその配列、answers.text に対応。現行の目的関数は単一の教師文字列を使うため、複数候補からデータセット順で最初の空でないテキストを利用する（複数正解に対する最大報酬は未導入）。不明な構造や空回答は明示エラーとし、メタデータを回答に変換しない。ログと GUI の検証結果には列名を記録する。既存ルーム形式・ANNA・P2P・GUI レイアウトは変更しない。

テスト: 合成データによる SFT/PPO/GRPO のマッピング、Trainer 初期化、GUI probe と関連回帰テスト計54件成功。実際の Hub データセット ID・answers の構造は報告ログから不明なため未検証。CUDA/MPS/WAN 長期学習も未検証。
