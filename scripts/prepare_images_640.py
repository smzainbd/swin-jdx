#!/usr/bin/env python3
"""
Extract aspect-restored 640x640 grayscale PNGs from local `data/archive.zip`
matching `data/processed/{train,val,test}_manifest.jsonl` (`orig_w`, `orig_h`).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from swinjdx.data.resize_and_remap import resize_and_pad_image

_WORKER_ZIP: zipfile.ZipFile | None = None
_WORKER_OUT_DIR: Path | None = None
_WORKER_SIZE: int = 640


def _init_worker(zip_path: str, out_dir: str, size: int) -> None:
    global _WORKER_ZIP, _WORKER_OUT_DIR, _WORKER_SIZE
    _WORKER_ZIP = zipfile.ZipFile(zip_path, "r")
    _WORKER_OUT_DIR = Path(out_dir)
    _WORKER_SIZE = int(size)


def _process_one(task: tuple[str, int, int]) -> bool:
    assert _WORKER_ZIP is not None and _WORKER_OUT_DIR is not None
    image_id, orig_w, orig_h = task
    out_path = _WORKER_OUT_DIR / f"{image_id}.png"
    if out_path.is_file() and out_path.stat().st_size > 0:
        return False

    member = f"vinbigdata/train/{image_id}.png"
    data = _WORKER_ZIP.read(member)
    with Image.open(io.BytesIO(data)) as im:
        gray = im.convert("L")
        out_im = resize_and_pad_image(gray, target_size=_WORKER_SIZE, orig_size=(orig_w, orig_h))

    tmp_path = _WORKER_OUT_DIR / f".tmp_{os.getpid()}_{image_id}.png"
    out_im.save(tmp_path, format="PNG")
    os.replace(tmp_path, out_path)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare aspect-restored 640x640 grayscale VinDr PNGs from archive.zip")
    parser.add_argument("--zip-path", type=Path, default=Path("data/archive.zip"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/local_images_640"))
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-images", type=int, default=0, help="If >0, only process first N images (smoke mode)")
    args = parser.parse_args()

    if not args.zip_path.is_file():
        raise FileNotFoundError(f"Local archive not found: {args.zip_path}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seen: dict[str, tuple[str, int, int]] = {}
    for split in ("train_manifest.jsonl", "val_manifest.jsonl", "test_manifest.jsonl"):
        mp = args.data_dir / split
        split_cnt = 0
        with mp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                iid = str(rec["image_id"])
                if iid not in seen:
                    seen[iid] = (iid, int(rec["orig_w"]), int(rec["orig_h"]))
                split_cnt += 1
                if args.max_images > 0 and split_cnt >= int(args.max_images):
                    break

    tasks = list(seen.values())

    pending = [
        t for t in tasks
        if not ((args.out_dir / f"{t[0]}.png").is_file() and (args.out_dir / f"{t[0]}.png").stat().st_size > 0)
    ]
    print(f"Total target images: {len(tasks)} | Already present: {len(tasks) - len(pending)} | To extract: {len(pending)}", flush=True)
    if not pending:
        return

    created = 0
    with ProcessPoolExecutor(
        max_workers=int(args.workers),
        initializer=_init_worker,
        initargs=(str(args.zip_path), str(args.out_dir), int(args.size)),
    ) as pool:
        for res in pool.map(_process_one, pending, chunksize=64):
            if res:
                created += 1
                if created % 2000 == 0:
                    print(f"Extracted {created}/{len(pending)} images...", flush=True)

    print(f"DONE: Extracted {created} images at {args.size}x{args.size} into {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
