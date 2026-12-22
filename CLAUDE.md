# code-search-index 作業ルール

- **PR 作成 = merge 行き**: auto-merge 有効 (required check `test`、squash、branch 自動削除)。試し PR は draft で。
- 全量再構築は `full-rebuild` workflow (shard 並列 + chunk/vector cache)。直列の index run で全量をやると runner VM 死の実績あり — やらない。
- 埋め込みモデル・`embed_text`・チャンク形状を変えたら full rebuild 必須。チャンク形状は `indexer/caches.py` の `CHUNKS_VERSION` を上げる (vector は中身が鍵なので使い回せる)。モデル・`embed_text` は cache key の `caches-v1` prefix も bump する。
- `kind="files"` の検索は「先頭の説明」の意味検索と、日本語 2 文字ずつの一致 (BM25) を順位で混ぜる。説明の行 (`lang=summary`) は重複検知に入れない。
- モデル名の正は `indexer/db.py` の `MODEL_NAME`。索引側とクエリ側 (mcp/server.py) は必ず同一モデル。
- mcp/server.py は mcp 1.x/2.x 両対応 import と `check_same_thread=False` を維持する (どちらも実地で踏んだ)。
- 呼び出し関係の SQL は `indexer/calls.py` と `mcp/server.py` に**同一テキストで 2 本**持つ (server.py は repo の `mcp/` が pip の mcp SDK を隠すため indexer を import できない)。片方だけ直さないこと — `tests/test_calls.py` がテキスト一致を検査する。
- 重複検知の台帳は Release asset `dup-pairs.json` (indexer/dedup.py が CI で更新)。閾値や除外は dedup.py の定数が正。
