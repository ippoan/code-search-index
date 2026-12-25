"""Look-alike types (mcp/type_twins.py)."""
import pathlib
import sqlite3
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "mcp"))
from type_twins import TypeTwins, parse_type  # noqa: E402


@pytest.mark.parametrize("lang, text, want", [
    ("rust", "/// 行 { a: b }\n#[derive(Debug, Clone)]\n#[serde(rename_all = \"camelCase\")]\npub(crate) struct Row<'a> {\n"
             "    /// 名前, 略称\n    #[serde(default)]\n    pub name: &'a str,\n    pub map: HashMap<String, Vec<i64>>,\n    r#type: Option<i32>\n}",
     ("Row", {"name": "&'a str", "map": "HashMap<String, Vec<i64>>", "type": "Option<i32>"})),
    ("rust", "pub struct Id(pub String);", None),
    ("rust", "struct Unit;", None),
    ("rust", "impl Row {\n    fn new() -> Self { Self { a: 1 } }\n}", None),
    ("typescript", "export interface Row<T> extends Base {\n  id: string; // 番号\n  at?: number\n  'k': { x: number; y: T }\n}",
     ("Row", {"id": "string", "at": "number (省略可)", "k": "{ x: number; y: T }"})),
    ("typescript", "export type Row = {\n  cb: (a: string) => void,\n  readonly n: 1 | 2\n};",
     ("Row", {"cb": "(a: string) => void", "n": "1 | 2"})),
    ("typescript", "type Name = string", None),
])
def test_parse_type(lang, text, want):
    assert parse_type(lang, text) == want


def twins_of(*rows):
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE chunks(id INTEGER PRIMARY KEY, repo, path, start_line, symbol, lang, text)")
    for i, (path, lang, name, fields) in enumerate(rows, 1):
        head = f"struct {name}" if lang == "rust" else f"interface {name}"
        body = "".join(f"  {f}: u8,\n" for f in fields)
        db.execute("INSERT INTO chunks VALUES(?, 'o/r', ?, 1, ?, ?, ?)", (i, path, name, lang, f"{head} {{\n{body}}}"))
    return TypeTwins(db)


def test_same_name_matches_loosely_and_other_names_only_closely():
    t = twins_of(("a.rs", "rust", "A", "abcde"),
                 ("b.rs", "rust", "A", "abcxy"),   # same name, 3 of 7 -> too far
                 ("c.rs", "rust", "A", "abcd"),    # same name, 4 of 5
                 ("d.rs", "rust", "D", "abcde"),   # other name, all
                 ("e.rs", "rust", "E", "abcdz"),   # other name, 4 of 6 -> too far
                 ("f.ts", "typescript", "A", "abcde"),       # other language
                 ("tests/g.rs", "rust", "A", "abcde"))       # test code
    assert [(s, x.where) for s, x in t.twins(1)] == [(1.0, "o/r/d.rs:1"), (0.8, "o/r/c.rs:1")]
    assert t.notes(1)[1] == "⚠ 似た型: o/r/c.rs:1 の A (欄の名前 4 個が一致 / こちらだけ e)"
    assert t.notes(6) == t.notes(7) == t.notes(99) == []


def test_a_long_list_is_cut():
    t = twins_of(*((f"{n}.rs", "rust", "A", "abc") for n in range(6)))
    assert len(t.notes(1)) == 4 and t.notes(1)[-1] == "⚠ 似た型: ほか 2 個"
