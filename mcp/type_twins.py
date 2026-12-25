"""Types that look like copies of each other: Rust structs and TypeScript
interfaces / object types whose field names mostly coincide.

The duplicate ledger (indexer/dedup.py) compares *files in different repos* by
embedding, so it misses two copies of a type inside one repo and copies whose
field types have drifted apart. This compares the fields themselves, at query
time, from the chunks already in the index — nothing extra is published.
"""
from __future__ import annotations

import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass

TS_LANGS = ("typescript", "tsx")
# Two types with the same name are probably meant to be the same thing, so a
# looser match is still worth showing; with different names, only a close one.
MIN_COMMON_SAME_NAME, MIN_SIM_SAME_NAME = 3, 0.5
MIN_COMMON, MIN_SIM = 5, 0.8
SHOWN = 3
DIFF_SHOWN = 4

_SKIP_PATH = re.compile(
    r"(^|/)(tests?|__tests__|fixtures?|vendor|generated|node_modules|examples?)/"
    r"|(^|/)test_[^/]*$|[._](test|spec)\.[^/]*$|\.d\.ts$")
_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
_ATTRIBUTE = re.compile(r"#\[(?:[^\[\]]|\[[^\]]*\])*\]")
_RUST = re.compile(
    r"\s*(?:pub(?:\([^)]*\))?\s+)?struct\s+(\w+)[^{;(]*\{(.*)\}\s*", re.S)
_TS = re.compile(
    r"\s*(?:export\s+)?(?:interface\s+(\w+)[^{]*|type\s+(\w+)[^={]*=\s*)"
    r"\{(.*)\}\s*;?\s*", re.S)
_RUST_FIELD = re.compile(r"(?:pub(?:\([^)]*\))?\s+)?(?:r#)?(\w+)\s*:(?!:)(.+)", re.S)
_TS_FIELD = re.compile(r"(?:readonly\s+)?[\"']?(\w+)[\"']?(\??)\s*:(.+)", re.S)


def _split(body: str, separators: str) -> list[str]:
    """Split on separators that are not nested in brackets."""
    out, depth, start = [], 0, 0
    for i, c in enumerate(body):
        if c in "<([{":
            depth += 1
        elif c in ")]}" or (c == ">" and body[i - 1:i] not in ("=", "-")):
            depth -= 1
        elif depth == 0 and c in separators:
            out.append(body[start:i])
            start = i + 1
    return [*out, body[start:]]


def parse_type(lang: str, text: str) -> tuple[str, dict[str, str]] | None:
    """(name, {field: type}) when the chunk is one struct / object type."""
    text = _COMMENT.sub("", text)
    if lang == "rust":
        m = _RUST.fullmatch(_ATTRIBUTE.sub("", text))
        parts, field = (_split(m[2], ","), _RUST_FIELD) if m else ([], None)
        name = m[1] if m else ""
    else:
        m = _TS.fullmatch(text)
        parts, field = (_split(m[3], ";,\n"), _TS_FIELD) if m else ([], None)
        name = (m[1] or m[2]) if m else ""
    if not m:
        return None
    fields = {}
    for part in parts:
        f = field.fullmatch(part.strip())
        if f:
            # an optional TS field is a different type from a required one
            kind = f[2] if lang == "rust" else f[3] + (" (省略可)" if f[2] else "")
            fields[f[1]] = " ".join(kind.split())
    return name, fields


@dataclass
class _Type:
    chunk_id: int
    repo: str
    where: str
    lang: str
    name: str
    fields: dict[str, str]


class TypeTwins:
    def __init__(self, db: sqlite3.Connection):
        self.types: dict[int, _Type] = {}
        self.by_field: dict[tuple[str, str], list[int]] = defaultdict(list)
        for cid, repo, path, line, lang, text in db.execute(
                "SELECT id, repo, path, start_line, lang, text FROM chunks "
                "WHERE symbol != '' AND (lang = 'rust' AND text LIKE '%struct %' "
                "OR lang IN (?, ?) AND (text LIKE '%interface %' OR text LIKE '%type %'))",
                TS_LANGS):
            if _SKIP_PATH.search(path):
                continue
            parsed = parse_type(lang, text)
            if parsed is None or len(parsed[1]) < MIN_COMMON_SAME_NAME:
                continue
            family = "rust" if lang == "rust" else "ts"
            self.types[cid] = _Type(cid, repo, f"{repo}/{path}:{line}", family, *parsed)
            for f in parsed[1]:
                self.by_field[family, f].append(cid)

    def named(self, query: str, repos: set[str] | None) -> list[int]:
        """Chunks defining a type the query mentions by name — the embedding
        model does not reliably rank those first."""
        words = set(re.findall(r"[A-Z]\w+", query, re.ASCII))
        return [t.chunk_id for t in self.types.values()
                if t.name in words and (repos is None or t.repo in repos)]

    def twins(self, chunk_id: int) -> list[tuple[float, _Type]]:
        """Look-alikes of the type in this chunk, closest first."""
        me = self.types.get(chunk_id)
        if me is None:
            return []
        common = Counter(c for f in me.fields for c in self.by_field[me.lang, f])
        out = []
        for cid, n in common.items():
            other = self.types[cid]
            if cid == chunk_id:
                continue
            sim = n / len(me.fields.keys() | other.fields.keys())
            need, floor = ((MIN_COMMON_SAME_NAME, MIN_SIM_SAME_NAME)
                           if other.name == me.name else (MIN_COMMON, MIN_SIM))
            if n >= need and sim >= floor:
                out.append((sim, other))
        return sorted(out, key=lambda t: (-t[0], t[1].where))

    def notes(self, chunk_id: int) -> list[str]:
        """One warning line per look-alike, with what differs."""
        found = self.twins(chunk_id)
        out = []
        for _, other in found[:SHOWN]:
            mine, theirs = self.types[chunk_id].fields, other.fields
            both = [f for f in mine if f in theirs]
            facts = [f"欄の名前 {len(both)} 個が一致"]
            for label, items in (
                    ("型が違う", [f"{f}: {mine[f]} ⇔ {theirs[f]}"
                              for f in both if mine[f] != theirs[f]]),
                    ("こちらだけ", [f for f in mine if f not in theirs]),
                    ("相手だけ", [f for f in theirs if f not in mine])):
                if items:
                    more = f" ほか {len(items) - DIFF_SHOWN}" if len(items) > DIFF_SHOWN else ""
                    facts.append(f"{label} {', '.join(items[:DIFF_SHOWN])}{more}")
            out.append(f"⚠ 似た型: {other.where} の {other.name} ({' / '.join(facts)})")
        if len(found) > SHOWN:
            out.append(f"⚠ 似た型: ほか {len(found) - SHOWN} 個")
        return out
