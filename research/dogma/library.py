# SPDX-License-Identifier: AGPL-3.0-or-later
"""Package the public Dogma readers, kits and split files for disconnected use."""

import argparse
import hashlib
import html
import json
import re
import zipfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent


def digest(b):
    return hashlib.sha256(b).hexdigest()


def splits(card):
    """Read Dogma's simple, one-file-per-split front matter without a YAML dependency."""
    header = card.split("---", 2)[1]
    result = {}
    config = split = None
    for line in header.splitlines():
        if line.startswith("- config_name: "):
            config = line.split()[-1]
        elif line.startswith("  - split: "):
            split = line.split()[-1]
        elif line.startswith("    path: "):
            name = line.split()[-1]
            if (
                not (split and config and re.fullmatch(r"[a-z0-9_/-]+\.jsonl", name))
                or name in result
                or name.startswith("/")
            ):
                raise ValueError("Check dataset paths")
            result[name] = (config, split)
            split = None
    if (
        not result
        or len(set(result.values())) != len(result)
        or len(result) != header.count("split:")
    ):
        raise ValueError("Check dataset splits")
    return result


def gather():
    card = (HERE / "DATASET.md").read_text(encoding="utf-8")
    files = {
        "DATASET.md": card.encode(),
        "check.py": Path(__file__).read_bytes(),
        "COPYING": (HERE.parents[1] / "LICENSE").read_bytes(),
    }
    readers = {}
    for file in sorted(HERE.glob("*/*.zip")) + [HERE / "dogma.zip"]:
        folder = file.parent
        name = folder.name
        if file.stem != name or name in readers:
            raise ValueError(f"Check kit {name}")
        hashes = json.loads((folder / "checksums.json").read_bytes())
        if digest(file.read_bytes()) != hashes[file.name]:
            raise ValueError(f"Rebuild {name}")
        with zipfile.ZipFile(file) as z:
            (index,) = [
                n for n in z.namelist() if PurePosixPath(n).name == "index.html"
            ]
            root = f"kits/{name}/"
            page = root + index
            readers[name] = page
            for key in z.namelist():
                if (
                    not re.fullmatch(r"[a-zA-Z0-9_./-]+", key)
                    or ".." in key.split("/")
                    or key.startswith("/")
                    or root + key in files
                ):
                    raise ValueError("Unsafe or duplicate kit member " + key)
                files[root + key] = z.read(key)
            if files[page] != (folder / "index.html").read_bytes():
                raise ValueError(f"Check reader {name}")
            # Keep each original archive beside its reader so offline download links work.
            files[str(PurePosixPath(page).with_name(file.name))] = file.read_bytes()
    table = []
    counts = {}
    for name, (config, split) in splits(card).items():
        content = (HERE / name).read_bytes()
        rows = content.splitlines()
        if not rows or any(not isinstance(json.loads(row), dict) for row in rows):
            raise ValueError(f"Check {name}")
        path = PurePosixPath(name)
        kit = path.parent.name or "dogma"
        matches = [
            k
            for k in files
            if k.startswith(f"kits/{kit}/")
            and k.endswith("/" + path.name)
            and files[k] == content
        ]
        if len(matches) != 1:
            raise ValueError(f"Kit has no unique copy of {name}")
        key = matches[0]
        counts[key] = len(rows)
        table.append(
            f'<li><a href="{key}" download>{html.escape(config)} / {html.escape(split)}</a> · {len(rows):,}</li>'
        )
    lead = (HERE / "index.html.in").read_text(encoding="utf-8")
    groups = re.findall(
        r'<a [^>]*href="https://apostate.sh/research/dogma/([a-z]+)/">([^<]+)</a> · ([^<]+)',
        lead,
    )
    groups.append(
        (
            "dogma",
            "Dogma",
            "Change the evidence or the reader’s opinion. Inspect one restored block at a time.",
        )
    )
    if set(readers) != {g[0] for g in groups} or len(groups) != len(readers):
        raise ValueError("List every study in the Dogma reader")
    links = "\n".join(
        f'<p><a class="reader" href="{readers[k]}">{title}</a> · {intro.strip()}</p>'
        for k, title, intro in groups
    )
    files["index.html"] = (
        f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dogma · Apostate Research</title>
<style>html{{color-scheme:light dark}}body{{font:17px/1.5 system-ui,sans-serif;max-width:64ch;margin:2em auto;padding:0 1em;overflow-wrap:anywhere}}summary{{cursor:pointer}}a{{text-underline-offset:.16em}}</style>
<main><header>Apostate Research</header>
<h1>Dogma</h1>
<p>What changes a model’s mind? Explore {len(readers)} studies offline. Each reader opens the recorded answers. Use Back to return here.</p>
<details><summary>Open the data · {sum(counts.values()):,} records in {len(counts)} splits</summary>
<p>Each file has one JSON object per line. Counts include repeated observations. Run <code>python -BS check.py</code> from this folder to check the extracted files.</p>
<ul>{"".join(table)}</ul></details>
{links}
<p><a href="DATASET.md">Dataset notes and credits</a> · <a href="COPYING">Code licence</a></p>
</main></html>"""
    ).encode()
    files["manifest.json"] = (
        json.dumps(
            {"rows": counts, "files": {k: digest(x) for k, x in files.items()}},
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode()
    return files


def verify():
    receipt = json.loads((HERE / "manifest.json").read_bytes())
    for name, expected in receipt["files"].items():
        if digest((HERE / name).read_bytes()) != expected:
            raise ValueError("Changed file " + name)
    rows = receipt["rows"]
    for path, count in rows.items():
        if len((HERE / path).read_bytes().splitlines()) != count:
            raise ValueError("Record count changed " + path)
    print(f"Verified {sum(rows.values()):,} records in {len(rows)} splits.")


def main():
    if (HERE / "manifest.json").is_file():
        verify()
        return
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "out", nargs="?", type=Path, help="New ZIP path outside research/dogma"
    )
    args = cli.parse_args()
    files = gather()
    if args.out:
        if HERE in args.out.resolve().parents:
            cli.error("Write the ZIP outside the study folder")
        with zipfile.ZipFile(args.out, "x") as z:
            for name, body in sorted(files.items()):
                item = zipfile.ZipInfo("Dogma/" + name)
                item.create_system = 3
                item.external_attr = 0o100644 << 16
                z.writestr(
                    item, body, compress_type=zipfile.ZIP_DEFLATED, compresslevel=8
                )
    print("Dogma library checked", len(files), "files.")


if __name__ == "__main__":
    main()
