"""Resize raw images so the shorter side is 256 px; save as RGB JPEG.

Resumable (skips files already processed). Unreadable images are listed in
data/processed_failed.txt.

Usage:
    python src/preprocess.py [--size 256] [--workers 8]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def resize_one(args):
    src, dst, size = args
    if dst.exists() and dst.stat().st_size > 0:
        return src.name, "exists"
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            w, h = im.size
            s = size / min(w, h)
            if s < 1:  # only downscale
                im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
            im.save(dst, "JPEG", quality=95)
        return src.name, "ok"
    except Exception as e:  # noqa: BLE001
        return src.name, f"failed: {type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=ROOT / "data/raw/images")
    ap.add_argument("--dst", default=ROOT / "data/processed")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    jobs = [(p, dst / p.name, args.size) for p in sorted(src.glob("*.jpg"))]

    counts, failed = {"ok": 0, "exists": 0, "failed": 0}, []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (name, status) in enumerate(ex.map(resize_one, jobs, chunksize=32), 1):
            if status.startswith("failed"):
                counts["failed"] += 1
                failed.append(f"{name}\t{status}")
            else:
                counts[status] += 1
            if i % 1000 == 0:
                print(f"[{i}/{len(jobs)}] {counts}", flush=True)

    (ROOT / "data/processed_failed.txt").write_text("\n".join(failed), encoding="utf-8")
    print(f"Done: {counts}")


if __name__ == "__main__":
    main()
