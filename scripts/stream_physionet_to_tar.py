#!/usr/bin/env python3
"""
Streaming PhysioNet VinDr-CXR DICOM -> 448x448 Letterbox PNG -> Sharded .tar Pipeline.

Designed for Google Colab CPU runtime (0 CU free / ~0.08 CU/hr paid) so users with limited
home internet NEVER download ~198 GB of raw DICOMs locally.
- Auto-fetches official PhysioNet CSVs (`image_labels_train.csv`, `image_labels_test.csv`) if missing.
- Uses thread-local `requests.Session` with pooled HTTPS connections + Colab Secrets auth.
- Decodes compressed DICOMs (JPEG, JPEG-LS, JPEG-2000 via pylibjpeg-openjpeg + python-gdcm),
  applies `apply_modality_lut` -> `apply_voi_lut(..., index=0)` -> `MONOCHROME1` inversion ->
  aspect-preserving 448x448 letterbox resize in RAM (zero raw DICOMs written to disk).
- Builds each 500-image shard `.tar` on fast local NVMe (`/tmp`), then atomically copies to Drive
  so Colab disconnects resume cleanly without Drive FUSE write stalls.
- Merges all shards into a single sequential `images_448.tar` (~1.30 GB for 15k / ~1.56 GB for 18k)
  plus SHA-256 digest.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import os
import shutil
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import requests
from PIL import Image
from requests.adapters import HTTPAdapter

try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut
except ImportError as exc:
    raise SystemExit(
        "Missing DICOM dependencies. Run in Colab:\n"
        "  pip install -q pydicom pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg python-gdcm requests pillow"
    ) from exc


PHYSIONET_BASE = "https://physionet.org/files/vindr-cxr/1.0.0"
_THREAD_LOCAL = threading.local()


def _login_physionet_session(sess: requests.Session, user: str, pwd: str) -> bool:
    """Authenticate via PhysioNet Django login form (supports both username and email)."""
    login_url = "https://physionet.org/login/"
    r_get = sess.get(login_url, timeout=30)
    csrf = sess.cookies.get("csrftoken", "")
    if not csrf:
        return False
    r_post = sess.post(
        login_url,
        data={"csrfmiddlewaretoken": csrf, "username": user, "password": pwd, "next": "/"},
        headers={"Referer": login_url},
        timeout=30,
        allow_redirects=True,
    )
    return "sessionid" in sess.cookies or r_post.status_code == 200


def _get_thread_session(user: str, pwd: str, token: str = "", pool_size: int = 8) -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "Wget/1.21.4"})
        if token:
            sess.headers.update({"Authorization": f"Bearer {token}"})
        else:
            sess.auth = (user, pwd)
        adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
        sess.mount("https://", adapter)
        _THREAD_LOCAL.session = sess
    return sess


def ensure_physionet_csv(
    local_path: Path, remote_relpath: str, user: str, pwd: str, token: str = ""
) -> Path:
    """Download a small official PhysioNet annotation CSV if not already present."""
    if local_path.exists() and local_path.stat().st_size > 0:
        return local_path
    local_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{PHYSIONET_BASE}/{remote_relpath}"
    sess = _get_thread_session(user, pwd, token=token)
    resp = sess.get(url, timeout=60)
    if resp.status_code == 403 and not token and user and pwd:
        # Retry with Django session cookie login (handles email-as-username or Basic Auth blocks)
        sess.auth = None
        if _login_physionet_session(sess, user, pwd):
            resp = sess.get(url, timeout=60)
    if resp.status_code != 200:
        hint = (
            "1) Check that PHYSIONET_USER is your PhysioNet USERNAME (not email) or use PHYSIONET_TOKEN "
            "(from physionet.org Settings -> Tokens with 'Download data' scope); "
            "2) Ensure you clicked 'Sign the data use agreement' at https://physionet.org/content/vindr-cxr/1.0.0/."
        )
        raise RuntimeError(f"Failed to fetch {url} (HTTP {resp.status_code}). {hint}")
    tmp = local_path.with_suffix(local_path.suffix + ".tmp")
    tmp.write_bytes(resp.content)
    os.replace(tmp, local_path)
    print(f"[CSV] Downloaded {remote_relpath} -> {local_path}")
    return local_path


def dicom_bytes_to_letterbox_png(
    raw_bytes: bytes, target_size: int = 448
) -> tuple[bytes, int, int, str]:
    """
    Decode raw VinDr-CXR DICOM bytes into an 8-bit grayscale letterboxed PNG.
    Returns: (png_bytes, orig_w, orig_h, photometric_interpretation)
    """
    ds = pydicom.dcmread(io.BytesIO(raw_bytes))
    mod_arr = apply_modality_lut(ds.pixel_array, ds).astype(np.float32)
    try:
        arr = apply_voi_lut(mod_arr, ds, index=0).astype(np.float32)
        if not np.isfinite(arr).all() or float(np.max(arr) - np.min(arr)) <= 1e-6:
            arr = mod_arr
    except Exception:  # noqa: BLE001
        arr = mod_arr

    if arr.ndim == 3:
        arr = arr[0] if arr.shape[0] <= 4 else arr[:, :, 0]

    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper()
    if photometric == "MONOCHROME1":
        arr = np.max(arr) - arr

    arr_min = float(np.min(arr))
    arr_max = float(np.max(arr))
    if arr_max - arr_min > 1e-6:
        arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
    else:
        arr = np.zeros_like(arr)
    img_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    orig_h, orig_w = img_u8.shape[:2]
    pil_img = Image.fromarray(img_u8)

    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (target_size, target_size), color=0)
    pad_left = (target_size - new_w) // 2
    pad_top = (target_size - new_h) // 2
    canvas.paste(resized, (pad_left, pad_top))

    out_buf = io.BytesIO()
    canvas.save(out_buf, format="PNG", optimize=True)
    return out_buf.getvalue(), orig_w, orig_h, photometric


def download_and_convert_one(
    user: str,
    pwd: str,
    split_dir: str,
    image_id: str,
    target_size: int,
    max_retries: int = 6,
) -> tuple[str, bytes | None, int, int, str, str | None]:
    """Stream one DICOM from PhysioNet in RAM, convert to letterbox PNG, return bytes (0 raw disk)."""
    url = f"{PHYSIONET_BASE}/{split_dir}/{image_id}.dicom"
    sess = _get_thread_session(user, pwd, token=os.environ.get("PHYSIONET_TOKEN", "").strip())
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = sess.get(url, timeout=60)
            if resp.status_code == 200:
                png_bytes, ow, oh, photo = dicom_bytes_to_letterbox_png(
                    resp.content, target_size=target_size
                )
                return image_id, png_bytes, ow, oh, photo, None
            if resp.status_code == 403 and user and pwd and not os.environ.get("PHYSIONET_TOKEN", "").strip():
                sess.auth = None
                if _login_physionet_session(sess, user, pwd):
                    last_err = "HTTP 403 -> refreshed Django session"
                    continue
            if resp.status_code in (429, 503):
                retry_after = float(resp.headers.get("Retry-After", min(4.0 * (2 ** (attempt - 1)), 60.0)))
                time.sleep(retry_after)
                last_err = f"HTTP {resp.status_code} (rate-limited)"
                continue
            last_err = f"HTTP {resp.status_code}"
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
        time.sleep(min(2.0 * (2 ** (attempt - 1)), 30.0))
    return image_id, None, 0, 0, "", last_err


def load_image_ids_from_csv(csv_path: Path, id_col: str = "image_id") -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = row[id_col].strip()
            if img_id and img_id not in seen:
                seen.add(img_id)
                ordered.append(img_id)
    return ordered


def process_split_in_shards(
    user: str,
    pwd: str,
    split_dir: str,
    image_ids: Sequence[str],
    shards_dir: Path,
    meta_csv_path: Path,
    target_size: int = 448,
    shard_size: int = 500,
    workers: int = 8,
) -> list[Path]:
    shards_dir.mkdir(parents=True, exist_ok=True)
    local_tmp_root = Path(tempfile.gettempdir()) / "swinjdx_shards"
    local_tmp_root.mkdir(parents=True, exist_ok=True)

    completed_shards: list[Path] = []
    n_shards = (len(image_ids) + shard_size - 1) // shard_size

    for s_idx in range(n_shards):
        shard_path = shards_dir / f"{split_dir}_shard_{s_idx:03d}.tar"
        shard_meta_path = shards_dir / f"{split_dir}_shard_{s_idx:03d}.meta.csv"
        batch = image_ids[s_idx * shard_size : (s_idx + 1) * shard_size]
        if shard_path.exists() and shard_meta_path.exists():
            with shard_meta_path.open("r", newline="", encoding="utf-8") as mf:
                existing_rows = sum(1 for _ in csv.DictReader(mf))
            if existing_rows == len(batch):
                print(f"[SKIP] {shard_path.name} verified ({existing_rows}/{len(batch)} imgs, resume-safe).")
                completed_shards.append(shard_path)
                continue
            print(f"[REBUILD] {shard_path.name} has {existing_rows} rows != expected {len(batch)}; rebuilding.")
        t0 = time.time()
        # Build shard on fast local NVMe (/tmp), then single sequential copy to Drive FUSE
        local_tar = local_tmp_root / f"{shard_path.name}.local"
        shard_meta: list[dict[str, object]] = []
        failures: list[tuple[str, str]] = []

        with tarfile.open(local_tar, "w") as tf:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [
                    ex.submit(
                        download_and_convert_one, user, pwd, split_dir, img_id, target_size
                    )
                    for img_id in batch
                ]
                done_cnt = 0
                for fut in concurrent.futures.as_completed(futs):
                    done_cnt += 1
                    img_id, png_bytes, ow, oh, photo, err = fut.result()
                    if err or png_bytes is None:
                        failures.append((img_id, str(err)))
                    else:
                        info = tarfile.TarInfo(name=f"images/{img_id}.png")
                        info.size = len(png_bytes)
                        tf.addfile(info, io.BytesIO(png_bytes))
                        shard_meta.append(
                            {
                                "image_id": img_id,
                                "split_dir": split_dir,
                                "orig_w": ow,
                                "orig_h": oh,
                                "photometric": photo,
                            }
                        )
                    if done_cnt % 25 == 0 or done_cnt == len(batch):
                        dt = max(time.time() - t0, 1e-3)
                        print(
                            f"  [{split_dir} shard {s_idx:03d}/{n_shards - 1:03d}] "
                            f"{done_cnt}/{len(batch)} ({dt:.1f}s, {done_cnt / dt:.1f} img/s, err={len(failures)})",
                            flush=True,
                        )

        if failures:
            local_tar.unlink(missing_ok=True)
            raise RuntimeError(
                f"Shard {s_idx:03d} had {len(failures)} failures (first 3: {failures[:3]}). "
                "Re-run script to retry this shard cleanly."
            )

        drive_tmp = shards_dir / f".{shard_path.name}.tmp"
        shutil.copy2(local_tar, drive_tmp)
        os.replace(drive_tmp, shard_path)
        local_tar.unlink(missing_ok=True)

        drive_meta_tmp = shards_dir / f".{shard_meta_path.name}.tmp"
        with drive_meta_tmp.open("w", newline="", encoding="utf-8") as mf:
            writer = csv.DictWriter(
                mf, fieldnames=["image_id", "split_dir", "orig_w", "orig_h", "photometric"]
            )
            writer.writeheader()
            writer.writerows(shard_meta)
        os.replace(drive_meta_tmp, shard_meta_path)

        elapsed = time.time() - t0
        print(
            f"[DONE] {shard_path.name} ({len(shard_meta)} imgs, "
            f"{shard_path.stat().st_size / 1e6:.1f} MB) in {elapsed:.1f}s"
        )
        completed_shards.append(shard_path)

    meta_rows: list[dict[str, object]] = []
    for s_idx in range(n_shards):
        shard_meta_path = shards_dir / f"{split_dir}_shard_{s_idx:03d}.meta.csv"
        with shard_meta_path.open("r", newline="", encoding="utf-8") as mf:
            meta_rows.extend(list(csv.DictReader(mf)))

    tmp_all_meta = meta_csv_path.with_suffix(".csv.tmp")
    with tmp_all_meta.open("w", newline="", encoding="utf-8") as mf:
        writer = csv.DictWriter(
            mf, fieldnames=["image_id", "split_dir", "orig_w", "orig_h", "photometric"]
        )
        writer.writeheader()
        writer.writerows(meta_rows)
    os.replace(tmp_all_meta, meta_csv_path)
    return completed_shards


def merge_shards_to_final_tar(shard_paths: Sequence[Path], final_tar: Path) -> str:
    """Merge all .tar shards on local /tmp, copy once to Drive, and return SHA-256 digest."""
    final_tar.parent.mkdir(parents=True, exist_ok=True)
    local_final = Path(tempfile.gettempdir()) / f"{final_tar.name}.local"
    with tarfile.open(local_final, "w") as out_tf:
        for sp in shard_paths:
            with tarfile.open(sp, "r") as in_tf:
                for member in in_tf.getmembers():
                    fobj = in_tf.extractfile(member)
                    if fobj is not None:
                        out_tf.addfile(member, fobj)

    h = hashlib.sha256()
    with local_final.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    drive_tmp = final_tar.with_suffix(".tar.tmp")
    shutil.copy2(local_final, drive_tmp)
    os.replace(drive_tmp, final_tar)
    local_final.unlink(missing_ok=True)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream PhysioNet VinDr-CXR DICOMs -> 448x448 letterbox PNG shards -> final .tar"
    )
    parser.add_argument("--raw-dir", type=Path, required=True, help="Dir for small annotation CSVs (auto-downloaded if missing)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output dir (e.g. /content/drive/MyDrive/SwinJDX/data/processed)")
    parser.add_argument("--include-official-test", action="store_true", help="Also stream the 3,000 official PhysioNet test DICOMs")
    parser.add_argument("--target-size", type=int, default=448, choices=[224, 448, 672])
    parser.add_argument("--shard-size", type=int, default=500)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-images", type=int, default=0, help="If >0, smoke-test on first N images per split")
    args = parser.parse_args()

    user = os.environ.get("PHYSIONET_USER", "").strip()
    pwd = os.environ.get("PHYSIONET_PASS", "").strip()
    token = os.environ.get("PHYSIONET_TOKEN", "").strip()
    if not token and (not user or not pwd):
        raise SystemExit(
            "Set PHYSIONET_TOKEN (recommended) or PHYSIONET_USER and PHYSIONET_PASS via Colab Secrets."
        )

    train_csv = ensure_physionet_csv(
        args.raw_dir / "image_labels_train.csv", "annotations/image_labels_train.csv", user, pwd, token=token
    )
    ensure_physionet_csv(
        args.raw_dir / "annotations_train.csv", "annotations/annotations_train.csv", user, pwd, token=token
    )

    train_ids = load_image_ids_from_csv(train_csv)
    if args.max_images == 0 and len(train_ids) != 15000:
        raise RuntimeError(f"Expected 15,000 unique train image_ids, found {len(train_ids)}")
    if args.max_images > 0:
        train_ids = train_ids[: args.max_images]

    is_smoke = args.max_images > 0
    suffix = "_smoke" if is_smoke else ""
    shards_dir = args.out_dir / f"shards_{args.target_size}{suffix}"
    all_shards = process_split_in_shards(
        user=user,
        pwd=pwd,
        split_dir="train",
        image_ids=train_ids,
        shards_dir=shards_dir,
        meta_csv_path=args.out_dir / f"vindr_train_dicom_meta_{args.target_size}{suffix}.csv",
        target_size=args.target_size,
        shard_size=args.shard_size,
        workers=args.workers,
    )

    if args.include_official_test:
        test_csv = ensure_physionet_csv(
            args.raw_dir / "image_labels_test.csv", "annotations/image_labels_test.csv", user, pwd, token=token
        )
        ensure_physionet_csv(
            args.raw_dir / "annotations_test.csv", "annotations/annotations_test.csv", user, pwd, token=token
        )
        test_ids = load_image_ids_from_csv(test_csv)
        if args.max_images == 0 and len(test_ids) != 3000:
            raise RuntimeError(f"Expected 3,000 unique test image_ids, found {len(test_ids)}")
        if args.max_images > 0:
            test_ids = test_ids[: args.max_images]
        all_shards.extend(
            process_split_in_shards(
                user=user,
                pwd=pwd,
                split_dir="test",
                image_ids=test_ids,
                shards_dir=shards_dir,
                meta_csv_path=args.out_dir / f"vindr_test_dicom_meta_{args.target_size}{suffix}.csv",
                target_size=args.target_size,
                shard_size=args.shard_size,
                workers=args.workers,
            )
        )

    final_tar = args.out_dir / f"images_{args.target_size}{suffix}.tar"
    sha256 = merge_shards_to_final_tar(all_shards, final_tar)
    size_gb = final_tar.stat().st_size / (1024**3)
    print(f"\nSUCCESS: {final_tar} ({size_gb:.2f} GB) | SHA-256: {sha256}")
    (args.out_dir / f"images_{args.target_size}{suffix}.tar.sha256").write_text(
        f"{sha256}  {final_tar.name}\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
