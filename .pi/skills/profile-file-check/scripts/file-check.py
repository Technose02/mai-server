#!/usr/bin/env python3
"""Check every file a profile references: exists, is a file, opens read-only.

Active profiles only: static_config_files/*.json (direct children, archived/ ignored by
the loader, so it is ignored here too). Every string value that looks like a path is
checked: absolute paths as-is, relative paths resolved against the profile's directory.

A field named `executable` is additionally required to have the exec bit (it is what the
gateway spawns). Output is a per-file table + one summary line; exit 1 if anything fails.
"""
import json
import os
import re
import sys
from pathlib import Path

PATH_EXTENSIONS = (
    ".gguf", ".bin", ".json", ".jsonl", ".txt", ".csv", ".md", ".safetensors",
    ".yaml", ".yml", ".toml", ".ini", ".jinja", ".py", ".sh", ".vocab", ".tokenizer",
    ".xml", ".model", ".dict",
)


def looks_like_path(value):
    if value.startswith(("/", "~", ".", "..")):
        return True
    if "/" in value:
        return True
    return Path(value).suffix.lower() in PATH_EXTENSIONS


def resolve(value, base):
    if value.startswith("~"):
        value = str(Path.home()) + value[1:]
    p = Path(value)
    if not p.is_absolute():
        p = base / p
    return p


def collect_strings(node, path, out):
    if isinstance(node, dict):
        for k, v in node.items():
            collect_strings(v, f"{path}.{k}" if path else k, out)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            collect_strings(v, f"{path}[{i}]", out)
    elif isinstance(node, str) and looks_like_path(node):
        out.append((path, node))


SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


def shard_siblings(path):
    """If `path` is one shard of a numbered split GGUF, return the other shard paths."""
    m = SHARD_RE.match(path.name)
    if not m:
        return []
    prefix, _, total = m.groups()
    total_i = int(total)
    return [path.parent / f"{prefix}-{i:05d}-of-{total_i:05d}.gguf" for i in range(1, total_i + 1)]


def check(path, must_exec):
    p = Path(path)
    if not p.exists():
        return "FAIL", "not found"
    if not p.is_file():
        return "FAIL", "is not a file"
    try:
        with open(p, "rb") as f:
            f.read(4)
    except OSError as e:
        return "FAIL", f"not readable: {e.strerror or e}"
    if must_exec and not (p.stat().st_mode & 0o111):
        return "FAIL", "not executable"
    if must_exec and not os.access(p, os.X_OK):
        return "FAIL", "not executable (X_OK denied)"
    size = p.stat().st_size
    return "OK", f"{p} ({size / 1e9:.2f} GB)" if size >= 1e9 else f"{p} ({size / 1e6:.1f} MB)" if size >= 1e6 else f"{p} ({size} B)"


def main():
    repo = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[4]
    cat = repo / "staticmodelconfig" / "static_config_files"
    if not cat.is_dir():
        print(f"REFUSE: {cat} not a directory", file=sys.stderr)
        return 2

    total = ok = fail = 0
    failures = []
    files = sorted(p for p in cat.glob("*.json") if p.is_file())
    if not files:
        print(f"REFUSE: no active profiles in {cat}", file=sys.stderr)
        return 2

    print(f"== active profiles ({len(files)}) — {cat} ==")
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"{f.stem}: JSON PARSE FAIL: {e}")
            total += 1; fail += 1
            failures.append(f"{f.stem}: JSON PARSE FAIL: {e}")
            continue
        strings = []
        collect_strings(data, "", strings)
        profile = data.get("profile", f.stem)
        print(f"\n{profile}  ({len(strings)} referenced path(s))")
        for field_path, value in strings:
            total += 1
            must_exec = field_path.split(".")[-1].split("[")[0] == "executable"
            resolved = resolve(value, f.parent)
            status, detail = check(resolved, must_exec)
            print(f"  [{status}] {field_path:<38} {detail}")
            if status == "OK":
                ok += 1
            else:
                fail += 1
                failures.append(f"{profile}: {field_path} -> {value}: {detail}")
            if field_path == "model.model-path":
                for sibling in shard_siblings(resolved):
                    if sibling == resolved:
                        continue
                    total += 1
                    s_status, s_detail = check(sibling, False)
                    print(f"  [{s_status}] {'model.shard':<38} {s_detail}")
                    if s_status == "OK":
                        ok += 1
                    else:
                        fail += 1
                        failures.append(f"{profile}: model.shard -> {sibling}: {s_detail}")

    print(f"\nsummary: {len(files)} profiles, {total} referenced path(s), {ok} OK, {fail} FAIL")
    if failures:
        print("\nFAILED references:")
        for f_ in failures:
            print(f"  {f_}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
