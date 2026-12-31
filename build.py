# SPDX-License-Identifier: GPL-3.0-or-later
"""Build deterministic Blender 4.5 add-ons or verify local ZIPs."""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "downloads"
PACKAGES = {"morpheion_agentkit": "morpheion-blender", "figure_guide": "figure-guide"}


def ascii_keys(pairs):
    if any(not key.isascii() for key, _ in pairs) or len(dict(pairs)) != len(pairs):
        raise ValueError("Expected unique ASCII JSON keys")
    return dict(pairs)


def pack(module):
    # Keep the installed module name stable across source directory renames.
    folder = ROOT / "plugins" / ("morpheion_blender" if module == "morpheion_agentkit" else module)
    source = (folder / "__init__.py").read_text("utf-8")
    info = next(n.value for n in ast.parse(source).body
                if isinstance(n, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "bl_info" for t in n.targets))
    metadata = ast.literal_eval(info)
    blender = ".".join(map(str, metadata["blender"][:2]))
    addon = ".".join(map(str, metadata["version"]))
    version = f"{blender}-{addon}"
    files = {n: (ROOT / n).read_bytes() for n in ("LICENSE", "NOTICE")}
    for path in sorted(folder.iterdir()):
        if path.suffix != ".py" and not (module == "figure_guide" and path.name == "catalog.json"):
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(path)
        data = path.read_bytes()
        if path.suffix == ".json":
            json.loads(data, object_pairs_hook=ascii_keys)
        if path.suffix == ".py":
            if not data.startswith(b"# SPDX-License-Identifier: GPL-3.0-or-later\n"):
                raise ValueError(path)
            compile(data, path.name, "exec")
        files[path.name] = data
    if module == "figure_guide" and "catalog.json" not in files:
        raise ValueError("Missing guide data")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, payload in files.items():
            info = zipfile.ZipInfo(module + "/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return f"{PACKAGES[module]}-{version}.zip", buf.getvalue()


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--check", action="store_true")
    check = args.parse_args().check
    for fixture in (ROOT / "tests/fixtures").glob("*.json"):
        json.loads(fixture.read_bytes(), object_pairs_hook=ascii_keys)
    if (ROOT / "plugins/figure_guide/json_io.py").read_bytes() != (ROOT / "plugins/morpheion_blender/json_io.py").read_bytes():
        raise ValueError("The independent installers must use the same JSON schema")
    archives = dict(pack(module) for module in PACKAGES)
    if not check:
        OUT.mkdir(exist_ok=True)
    for name, data in archives.items():
        path = OUT / name
        if not check:
            path.write_bytes(data)
        with zipfile.ZipFile(path) as z, zipfile.ZipFile(io.BytesIO(data)) as expected:
            if z.testzip() or z.namelist() != expected.namelist() or any(
                z.read(k) != expected.read(k) for k in z.namelist()
            ):
                raise ValueError(f"Archive differs from source: {name}")
        print(name, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
