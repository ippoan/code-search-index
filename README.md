# code-search-index

ippoan の **public repo 横断・意味検索(セマンティックコード検索)** のインデックスと MCP server。

- 索引: GitHub Actions が日次で全 public repo を diff 駆動で再インデックスし、
  sqlite-vec の DB を [Release `index`](../../releases/tag/index) に publish する
- 検索: `mcp/server.py` が DB を取得して MCP tool `semantic_code_search` を提供する
- 呼び出し関係: SCIP 由来の `calls.db` から MCP tool `find_callers` が呼び出し元を列挙する
- 埋め込みモデル: `jinaai/jina-embeddings-v2-base-code`(768 次元、ONNX/CPU)。
  **索引側とクエリ側は必ず同一モデル**。モデルを変えたら自動で全量再構築される

## 仕組み

```
.github/workflows/index.yml   日次 cron + workflow_dispatch
  ├─ Release から前回 DB を取得(なければ全量build)
  ├─ 全 public repo を clone --filter=blob:none
  ├─ 前回 commit との git diff --name-status で変更ファイルのみ再処理
  ├─ tree-sitter で関数/クラス単位にチャンク化 (indexer/chunker.py)
  ├─ ファイル先頭の説明コメントを別の 1 件に (lang=summary。機能・画面を探す `kind="files"` が使う)
  ├─ fastembed (ONNX) で埋め込み → sqlite-vec
  ├─ gzip して Release asset `code-index.db.gz` を差し替え(常に最新 1 本)
  └─ 同じ DB を Actions artifact にも保存(直近 14 日分の履歴・デバッグ用)
```

pip は setup-python の cache、埋め込みモデル(~150MB)は actions/cache で
キャッシュされるため、2 回目以降の run はダウンロードなしで始まる。

## MCP server のセットアップ(常駐マシン)

**このマシンに既にある clone を使う。MCP のために 2 つ目を作らない** —
2 つ目の clone は誰も pull しないので黙ってズレる(実測: 2 PR 遅れたまま
動いていた)。venv は repo の外に置けば、clone はふつうの checkout のままで、
各マシンの既存の同期手段がそのまま効く。

```bash
cd <この repo の clone>
python3 -m venv ~/.venvs/code-search
~/.venvs/code-search/bin/pip install -r mcp/requirements.txt
claude mcp add -s user code-search -- ~/.venvs/code-search/bin/python $PWD/mcp/server.py
```

push 時の重複警告 hook (`scripts/pre-push-similar.sh`) も使うなら、同じ venv に
`requirements.txt` も入れる(`mcp/requirements.txt` だけでは `indexer` を
import できない)。別の interpreter を使うなら `CODE_SEARCH_PY` で指す。

server は起動時に読んだコードで動き続けるので、答えの末尾に自分の revision を
`code @ <sha>` として添える。clone が先に進んでいれば
「作業ツリーは <sha> に進んでいます」も付く(セッションを開き直せば新しくなる)。

DB は `~/.cache/code-search-index/` に置かれ、6 時間ごとに Release の
更新をチェックして差し替える(`CODE_INDEX_REFRESH_SECONDS` で変更可)。
初回クエリ時にモデルをロードするため、最初の 1 回だけ数十秒かかる。

MCP を介さず手動で最新 DB をローカルへ同期するには:

```bash
./scripts/sync-db.sh
```

同期される asset は 3 本 (`code-index.db.gz` / `dup-pairs.json` / `calls.db.gz`)。
いずれも Release API の `digest` と突き合わせた **sha256 検証付き**で、合わない
バイト列は捨てて前回のファイルを維持する。未公開の asset は skip するだけで
失敗にはしない。`mcp/server.py` も同じ検証を通して同じキャッシュを読む。

### 似た型の警告

検索結果が Rust の struct か TypeScript の interface / object 型の定義なら、欄の名前が
ほぼ同じ型を `⚠ 似た型: …` として添え、型の食い違いと片方だけにある欄も出す
(`mcp/type_twins.py`)。重複台帳 `dup-pairs.json` は**別 repo のファイル同士**しか比べないので、
同じ repo の中の写しはこちらだけが拾う。索引の中身から検索時に計算するので、索引の作り直しは要らない。
検索文に型の名前をそのまま書くと、その定義を先頭に出す (欄が 3 個以上の型だけ)。

## 呼び出し関係 (calls.db / find_callers)

意味検索の索引は「定義の目録」なので、trait 越しや dispatch table 経由の
**呼び出し**は答えられない。それを埋めるのが SCIP 由来の `calls.db` で、
同じ Release `index` に **`calls.db.gz` という別 asset**として置かれる
(`code-index.db.gz` とは独立。互いに触らない)。

### 引く (find_callers)

`calls.db` を引いて**呼び出し元**を列挙する MCP tool が `find_callers`:

```
find_callers(symbol="resolve_tenant")                  # 定義の名前で
find_callers(path="src/router.rs", lines="40-80")      # その行にある定義で
find_callers(symbol="save", repo="ippoan/auth-worker") # 定義を repo で絞る
```

返すのは呼び出し元の `repo/path:line`・それを囲む定義の名前・role
(`reference` / `implementation`。`type_definition` は列としては在るが、
現状の 2 repo では 0 件 — どちらの indexer も出さない)、そして**鮮度**
(各 repo の `commit_sha` と `meta.updated_at`) — いつ・どの木から作られた答えかを
必ず添える。

**trait/interface 越しは 1 ホップ辿る。** 呼び出しは実装された側 (trait method)
に解決されるので、具象 impl の refs は 0 件になる。impl を指定されたら
`role='implementation'` の行を辿って実装元を対象に足す (実測: `R2Backend::download`
単体では 0 件、実装元の `StorageBackend::download` 経由で 8 crate 38 件)。

**`lines` を付けたら、その範囲を含む一番内側の定義だけを対象にする。** ファイル全体に
またがる module/class も範囲に重なるが、その参照は「そのモジュールを `use` した箇所」
であって、聞かれた関数の呼び出し元ではないため。`lines` 無し (= ファイル全体) なら
広い定義も残す。

MCP tool が遅延ロードで見えないときは同じ検索を CLI から叩ける:

```bash
python -m indexer.calls --symbol resolve_tenant
python -m indexer.calls --path indexer/db.py --lines 11-20 --json
```

`calls.db` がまだ Release に無い間、tool は落ちずに「呼び出し関係の索引が
まだありません」と返す。

### 作る (.github/workflows/scip.yml)

```
workflow_dispatch のみ (日次 cron には未搭載)
  ├─ 対象 repo を actions/checkout して依存を入れる
  │    TS   : npm ci → npx @sourcegraph/scip-typescript index
  │    Rust : rustup component add rust-analyzer → rust-analyzer scip .
  ├─ scip CLI (release binary, sha256 検証) で `scip print --json`
  ├─ python -m indexer.scip で symbols / refs に ingest (indexer/scip.py)
  └─ gzip して Release asset `calls.db.gz` を --clobber で差し替え
```

`refs.enclosing_symbol_id` が索引の中心で、**参照を囲む定義 = 呼び出し元**。
SCIP の Occurrence が持つ `enclosing_range` (定義の本体範囲) と参照位置を
突き合わせて決める。ローカルで作るには:

```bash
scip print --json index.scip > auth-worker.json
python -m indexer.scip --repo ippoan/auth-worker --json auth-worker.json --db calls.db
```

## 手動再構築

Actions → index → Run workflow。`full_rebuild=true` で全量作り直し、
`only=repo1,repo2` で対象 repo を絞れる。

## ローカルでインデックスを作る

```bash
venv/bin/pip install -r requirements.txt
venv/bin/python -m indexer --org ippoan --db code-index.db --only cc-relay
```

## 範囲外(v1)

- private repo(rust-ichibanboshi / nuxt-dtako-admin 等)は索引に**含まれない**。
  含める場合は PAT + 非公開ストレージ(R2)の別レーンが必要
- 完全一致検索(識別子の全件列挙)は対象外 — それは clone + rg の仕事
