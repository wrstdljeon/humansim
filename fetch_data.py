"""Download the free public datasets POPULACE is built from.

Reads the file list from config/populace/sources.yaml and saves everything to data/raw/.
Files already there are skipped, so it is safe to re-run.

    python fetch_data.py                 # all sources
    python fetch_data.py --only gss shed # some sources
    python fetch_data.py --list          # show what would be downloaded, with licenses

Total download is about 1 GB (the Census ACS person and household files are most of it).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def jobs(cfg: dict, only: list[str] | None):
    for name, src in cfg["sources"].items():
        if only and name not in only:
            continue
        base = src.get("base_url", "")
        for f in src.get("files", []):
            url = f["url"] if f["url"].startswith("http") else base + f["url"]
            save = f.get("save") or url.rsplit("/", 1)[-1]
            yield name, src, url, save


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "humansim-populace/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as out:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r    {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=HERE / "config/populace/sources.yaml")
    ap.add_argument("--raw", default=HERE / "data/raw")
    ap.add_argument("--only", nargs="*", help="source names, e.g. acs gss shed nhanes")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    raw = Path(a.raw)
    raw.mkdir(parents=True, exist_ok=True)
    failed, seen = [], set()
    for name, src, url, save in jobs(cfg, a.only):
        if name not in seen:
            seen.add(name)
            print(f"\n[{name}] {src.get('name', '')}\n  license: {src.get('license', '?')}")
        dest = raw / save
        if a.list:
            print(f"  {url} -> {dest}" + ("   (browser only)" if src.get("browser_only") else ""))
            continue
        if dest.exists() and dest.stat().st_size < 20_000 and dest.read_bytes()[:200].lstrip().lower().startswith(b"<"):
            print(f"  {save} is a web page, not data (the site blocked the download); deleting it")
            dest.unlink()
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  have {save}")
            continue
        if src.get("browser_only"):
            print(f"  MISSING {save}: this site blocks scripts. Open {url} in a browser and save it into {raw}")
            continue
        print(f"  get  {save}")
        try:
            download(url, dest)
        except Exception as e:  # keep going; report at the end
            print(f"    FAILED: {e}")
            failed.append((name, url))
    if failed:
        print("\nSome downloads failed. Retry, or download these by hand into", raw)
        for name, url in failed:
            print(f"  [{name}] {url}")
        return 1
    if not a.list:
        print(f"\nDone. Next: python build_populace.py   (reads {raw})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
