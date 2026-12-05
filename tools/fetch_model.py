"""Fetch the recorded Ollama manifest's blobs into an isolated model cache."""
from hashlib import file_digest
from pathlib import Path
from urllib.request import Request, urlopen
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "work/model-cache"
SPEC = ROOT / "configs/ollama-manifest.json"
BASE = "https://registry.ollama.ai/v2/library/deepseek-r1/blobs/"


def valid(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest() == digest


def main():
    manifest = json.loads(SPEC.read_text())
    blobs = CACHE / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    for layer in [manifest["config"], *manifest["layers"]]:
        algorithm, digest = layer["digest"].split(":")
        if algorithm != "sha256" or len(digest) != 64:
            raise ValueError("Unexpected model digest")
        dest = blobs / ("sha256-" + digest)
        if valid(dest, layer["size"], digest):
            continue
        tmp = dest.with_suffix(".part")
        print(f"Fetching {layer['mediaType']} ({layer['size']:,} bytes)", flush=True)
        req = Request(BASE + layer["digest"], headers={"User-Agent": "r1-kernel-experiments"})
        with urlopen(req, timeout=120) as response, tmp.open("wb") as output:
            shutil.copyfileobj(response, output, 4 * 1024 * 1024)
        if not valid(tmp, layer["size"], digest):
            raise ValueError(f"Download checksum mismatch for {dest.name}")
        tmp.replace(dest)
    tag = CACHE / "manifests/registry.ollama.ai/library/deepseek-r1/8b"
    tag.parent.mkdir(parents=True, exist_ok=True)
    tag.write_bytes(SPEC.read_bytes())
    print(CACHE)


if __name__ == "__main__":
    main()
