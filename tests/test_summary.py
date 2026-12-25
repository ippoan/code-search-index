"""File summaries: extraction (indexer) and lookup (mcp/server.py)."""
import importlib.util
import pathlib
import sys
import types

import pytest

from indexer import chunker, db as dbm, search

ROOT = pathlib.Path(__file__).resolve().parents[1]


def summary(path, text):
    ch = chunker.summary_chunk(path, text, "." + path.rsplit(".", 1)[-1])
    return ch and ch.text


@pytest.mark.parametrize("path, text, want", [
    ("a/Roster.vue", '<script setup lang="ts">\n/**\n * 勤務割を入れる窓。点呼簿で開く画面です。\n *\n * - 詳しく\n */\nimport x\n',
     "勤務割を入れる窓。点呼簿で開く画面です。\n\n- 詳しく"),
    ("a/x.ts", "import a from 'a'\nimport b from 'b'\n\n/** The queue of unsent rows. */\nexport const q = 1\n",
     "The queue of unsent rows."),
    ("a/y.ts", "// Reads one record.\n// Then closes the port.\nconst x = 1\n", "Reads one record.\nThen closes the port."),
    ("src/lib.rs", "//! Tenant resolution from KV.\n//! Used by all workers.\nuse x;\n", "Tenant resolution from KV.\nUsed by all workers."),
    ("m.py", '#!/usr/bin/env python\n"""Merge the shard databases."""\nimport os\n', "Merge the shard databases."),
    ("s.sh", "#!/bin/bash\n# Fetch the published index.\nset -e\n", "Fetch the published index."),
    ("m.go", "package main\n\n// main starts the relay server.\nfunc main() {}\n", "main starts the relay server."),
])
def test_opening_comment(path, text, want):
    assert summary(path, text) == want


@pytest.mark.parametrize("path, text", [
    ("a/x.ts", "const a = 1\n/** Not the opening comment. */\n"),
    ("a/x.ts", "/** short */\n"),
    ("a/x.ts", "/** Copyright 2020 Someone, Licensed under MIT */\n"),
    ("a/x.test.ts", "/** Checks everything about the queue. */\n"),
    ("web/tests/x.ts", "/** Checks everything about the queue. */\n"),
    ("a/x.d.ts", "/** Types for the wasm module here. */\n"),
    ("src/lib.rs", "// a plain comment is not a module doc\nuse x;\n"),
    ("README.md", "# A long enough heading here\n"),
])
def test_no_summary(path, text):
    assert summary(path, text) is None


def test_summary_is_capped_and_comes_before_the_chunks():
    text = "/** " + "あ" * 1000 + " */\nexport function f() {\n  return 1\n}\n"
    rows = chunker.file_chunks("a/x.ts", text, ".ts")
    assert [lang for _, _, lang in rows][0] == "summary"
    assert len(rows[0][1].text) == chunker.SUMMARY_MAX_CHARS
    assert [ch for _, ch, _ in rows[1:]] == chunker.chunk_file(text, ".ts")


@pytest.fixture
def server(monkeypatch):
    """mcp/server.py without the mcp SDK (CI does not install it)."""
    fake = types.ModuleType("mcp.server.mcpserver")

    class MCPServer:
        def __init__(self, _name): pass
        def tool(self): return lambda f: f
    fake.MCPServer = MCPServer
    for name in ("mcp", "mcp.server"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", fake)
    monkeypatch.syspath_prepend(str(ROOT / "mcp"))  # its sibling modules
    spec = importlib.util.spec_from_file_location("csi_server", ROOT / "mcp" / "server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def axis(i):
    return [1.0 if n == i else 0.0 for n in range(dbm.DIMS)]


@pytest.fixture
def db(tmp_path):
    conn = dbm.open_db(str(tmp_path / "i.db"))
    # 100 chunks of another repo sit nearer to the query than anything in org/app
    for n in range(100):
        dbm.insert_chunk(conn, "org/other", f"o{n}.ts", chunker.Chunk(1, 3, "", f"other {n}"), "typescript", axis(0))
    for path, lang, text, vec in [
        ("web/Roster.vue", "summary", "運行管理者の勤務割を入れる窓", axis(5)),
        ("web/Map.vue", "summary", "電話の前後の位置を地図に出す", axis(6)),
        ("web/Roster.vue", "vue", "<template/>", axis(1)),
        ("docs/a.md", "markdown", "# 勤務割", axis(2)),
    ]:
        dbm.insert_chunk(conn, "org/app", path, chunker.Chunk(1, 3, "", text), lang, vec)
    for repo in ("org/app", "org/other"):
        dbm.set_repo_commit(conn, repo, "abc", "now")
    conn.commit()
    return conn


@pytest.fixture
def ask(server, db, monkeypatch):
    monkeypatch.setattr(server, "_ensure_db", lambda: db)
    monkeypatch.setattr(server, "_ensure_model", lambda: types.SimpleNamespace(embed=lambda q: [axis(0)]))
    monkeypatch.setattr(server, "_load_dup_map", dict)
    return server.semantic_code_search


def test_files_are_found_by_words_the_embedding_misses(ask):
    out = ask("勤務割の画面", repo="org/app", kind="files")
    assert out.split("\n")[1] == "- org/app/web/Roster.vue — 運行管理者の勤務割を入れる窓"
    assert "## org/" not in out


def test_repo_is_filtered_before_the_limit(ask):
    out = ask("x", k=2, repo="app")
    assert "org/app/web/Roster.vue:1-3" in out and "org/app/docs/a.md:1-3" in out
    assert "org/other" not in out
    assert "docs/a.md:1-3" not in ask("x", k=2, repo="org/app", kind="code")
    assert "org/other/o" in ask("x", k=2)


def test_a_type_hit_names_its_look_alike(ask, db):
    text = "pub struct Row {{\n    pub id: i64,\n    pub name: String,\n    pub at: {},\n}}"
    for path, at in (("src/a.rs", "i64"), ("src/b.rs", "String")):
        dbm.insert_chunk(db, "org/types", path, chunker.Chunk(7, 11, "Row", text.format(at)), "rust", axis(0))
    # unrelated by meaning, asked for by name
    dbm.insert_chunk(db, "org/types", "src/c.rs", chunker.Chunk(1, 5, "Zed", text.format("u8").replace("Row", "Zed")), "rust", axis(9))
    dbm.set_repo_commit(db, "org/types", "abc", "now")
    out = ask("x", k=2, repo="org/types")
    assert "⚠ 似た型: org/types/src/b.rs:7 の Row (欄の名前 3 個が一致 / 型が違う at: i64 ⇔ String)" in out
    assert ask("Zed の欄", k=1, repo="org/types").startswith("## org/types/src/c.rs:1-5  (Zed)  [名前が一致]")
    assert "[名前が一致]" not in ask("Zed の欄", k=1, repo="org/app")


def test_bad_arguments_and_an_index_without_summaries(ask, db):
    assert "索引にありません" in ask("x", repo="nope")
    assert "all / code / files" in ask("x", kind="docs")
    db.execute("DELETE FROM chunks WHERE lang = 'summary'")
    assert "先頭の説明" not in ask("x", repo="org/app")
    assert ask("x", repo="org/app", kind="files") == "no results"


def test_duplicate_search_ignores_summaries(db):
    assert all(h.lang != "summary" for h in search.search(db, axis(5), k=200))
