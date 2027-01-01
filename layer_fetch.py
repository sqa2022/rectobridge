"""Read the public surfaces named in the FiberJoin example files."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from layer_panels import cache_key, panels
from prepare import HOST, get


def public(scroll, key):
    prefix = f"s3://vesuvius-challenge-open-data/{scroll}/"
    if (
        not key.startswith(prefix)
        or ".." in key
        or not re.fullmatch(r"PHerc\w+", scroll)
    ):
        raise ValueError("Expected a public scroll path")
    return HOST + scroll + "/" + key[len(prefix) :]


def plan(root, cache):
    for name, case, config, _ in panels(root):
        dest = cache / cache_key(name, case)
        spec = json.loads(config.read_bytes())
        level = int(spec["level"])
        for item in spec["segments"]:
            if not re.fullmatch(r"w?[0-9]+(?:-[a-zA-Z0-9_]+)?", item["name"]):
                raise ValueError("Unexpected sheet name")
            folder = dest / item["name"]
            for axis in "xyz":
                filename = axis + ".tif"
                yield folder / filename, public(name, item["mesh"]) + "/" + filename
            yield (
                folder / f"{level}.json",
                public(name, item["volume"]) + f"/{level}/.zarray",
            )
        yield dest / "ct.json", public(name, spec["ct"]) + "/.zarray"


def read(entry):
    path, url = entry
    if path.is_file():
        return
    data = get(url)
    if path.suffix == ".json":
        json.loads(data)
    elif data[:2] not in (b"II", b"MM"):
        raise ValueError(f"Bad TIFF at {url}")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fiberjoin", type=Path)
    parser.add_argument("cache", type=Path)
    a = parser.parse_args()
    files = {}
    for path, url in plan(a.fiberjoin, a.cache):
        if files.setdefault(path, url) != url:
            raise ValueError(f"Conflicting sources for {path}")
    with ThreadPoolExecutor(6) as pool:
        for _ in pool.map(read, files.items()):
            pass
