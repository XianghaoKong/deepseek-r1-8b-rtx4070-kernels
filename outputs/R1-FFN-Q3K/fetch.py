"""Fetch only the BF16 up/gate tensors from the pinned official safetensors."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import local
import json
import os
import re
import struct
import time

import requests

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work/r1-ffn-q3k"
SOURCE = WORK / "source"
REV = "6e8885a6ff5c1dc5201574c8fd700323f23c25fa"
BASE = f"https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B/resolve/{REV}/"
CHUNK = 16 * 1024**2
thread = local()


def session():
    if not hasattr(thread, "http"):
        thread.http = requests.Session()
    return thread.http


def get_range(filename, start, size, dest=None):
    stop = start + size - 1
    for attempt in range(6):
        try:
            with session().get(BASE + filename, params={"r1range": f"{start}-{stop}"},
                               headers={"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"},
                               stream=True, timeout=(15, 65)) as response:
                response.raise_for_status()
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if response.status_code != 206 or not match or (int(match[1]), int(match[2])) != (start, stop):
                    raise ValueError("Unexpected content range")
                if dest is None:
                    value = response.content
                    if len(value) != size:
                        raise ValueError("Short metadata read")
                    return value
                temp = dest.with_suffix(".part")
                with temp.open("wb") as fp:
                    for chunk in response.iter_content(256 * 1024):
                        fp.write(chunk)
                if temp.stat().st_size != size:
                    raise ValueError("Short weight read")
                temp.replace(dest)
                return
        except (requests.RequestException, ValueError, OSError):
            if attempt == 5:
                raise
            time.sleep(min(2**attempt, 12))


def main():
    SOURCE.mkdir(parents=True, exist_ok=True)
    files = [f"model-{i:05}-of-000002.safetensors" for i in (1, 2)]
    jobs = []
    for filename in files:
        header_size, = struct.unpack("<Q", get_range(filename, 0, 8))
        header = json.loads(get_range(filename, 8, header_size))
        for name, item in header.items():
            match = re.fullmatch(r"model\.layers\.(\d+)\.mlp\.(up|gate)_proj\.weight", name)
            if not match:
                continue
            lo, hi = item["data_offsets"]
            assert item["shape"] == [12288, 4096] and item["dtype"] == "BF16" and hi-lo == CHUNK * 6
            for i in range(6):
                stem = f"blk.{int(match[1])}.ffn_{match[2]}.{i}.bf16"
                jobs.append((filename, 8+header_size+lo+i*CHUNK, CHUNK, stem))
    assert len(jobs) == 432 and len({j[3] for j in jobs}) == 432
    (WORK / "source-index.json").write_text(json.dumps(dict(revision=REV, ranges=jobs), indent=1))
    pending = [j for j in jobs if not (SOURCE/j[3]).is_file() or (SOURCE/j[3]).stat().st_size != CHUNK]
    print(f"{len(jobs)-len(pending)}/{len(jobs)} chunks cached, 6912 MiB total", flush=True)
    with ThreadPoolExecutor(max_workers=int(os.getenv("R1_FETCH_THREADS", "12"))) as pool:
        futures = [pool.submit(get_range, shard, start, n, SOURCE/name) for shard, start, n, name in pending]
        for i, future in enumerate(as_completed(futures), start=len(jobs)-len(pending)+1):
            future.result()
            if i == 1 or i % 24 == 0:
                print(f"{i}/432 chunks", flush=True)


if __name__ == "__main__":
    main()
