"""Download Fitzpatrick17k images from the URLs in the CSV.

Resumable: images already on disk are skipped. Every attempt is logged to
data/raw/download_log.csv (md5hash, status, detail). Standard library only.

Usage:
    python src/download.py [--workers 16] [--retries 3]
"""
import argparse
import csv
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "raw" / "fitzpatrick17k.csv"
IMG_DIR = ROOT / "data" / "raw" / "images"
LOG_PATH = ROOT / "data" / "raw" / "download_log.csv"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}


def fetch(md5: str, url: str, retries: int, timeout: int = 30):
    out = IMG_DIR / f"{md5}.jpg"
    if out.exists() and out.stat().st_size > 0:
        return md5, "exists", ""
    if not url:
        return md5, "failed", "no url"
    err = ""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            if len(data) < 1000:  # tiny responses are error pages
                err = f"too small ({len(data)} bytes)"
                break
            tmp = out.with_suffix(".part")
            tmp.write_bytes(data)
            os.replace(tmp, out)
            return md5, "ok", ""
        except Exception as e:  # noqa: BLE001 - log any failure
            err = f"{type(e).__name__}: {e}"
            if "404" in err or "403" in err or "410" in err:
                break
            time.sleep(1.5 * (attempt + 1))
    return md5, "failed", err[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # Atlas Dermatologico links are mostly alive; DermaAmin links are mostly dead.
    # Download Atlas first so usable images arrive early.
    rows.sort(key=lambda r: (not r["url"].strip(), "dermaamin" in r["url"]))

    counts = {"ok": 0, "exists": 0, "failed": 0}
    t0 = time.time()
    with open(LOG_PATH, "w", newline="", encoding="utf-8") as logf, \
            ThreadPoolExecutor(max_workers=args.workers) as ex:
        log = csv.writer(logf)
        log.writerow(["md5hash", "status", "detail"])
        futs = [ex.submit(fetch, r["md5hash"], r["url"].strip(), args.retries) for r in rows]
        for i, fut in enumerate(as_completed(futs), 1):
            md5, status, detail = fut.result()
            counts[status] += 1
            log.writerow([md5, status, detail])
            if i % 250 == 0 or i == len(futs):
                logf.flush()
                rate = i / (time.time() - t0)
                print(f"[{i}/{len(futs)}] ok={counts['ok']} exists={counts['exists']} "
                      f"failed={counts['failed']} ({rate:.1f}/s)", flush=True)

    total_ok = counts["ok"] + counts["exists"]
    print(f"\nDone. Available images: {total_ok}/{len(rows)} "
          f"({100 * total_ok / len(rows):.1f}%). Failed: {counts['failed']}.")


if __name__ == "__main__":
    main()
