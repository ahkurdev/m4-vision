"""Fast streaming scraper: expands dataset/bmw_m4/ to 2000 photos & dataset/other_cars/ to 200 photos."""

import hashlib
import io
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

USER_AGENT = "RustVisionBMWM4Dataset/2.1 (educational assignment; polite parallel fetch)"
TARGET_BMW = 2000
TARGET_OTHER = 200
MAX_WORKERS = 8

BAD_WORDS = [
    "interior", "engine", "wheel", "logo", "badge", "emblem", "cockpit",
    "dashboard", "steering", "seat", "motor", "drawing", "diagram", "scale",
    "toy", "lego", "gta", "game", "forza", "sketch", "poster", "key",
    "headlight", "taillight", "exhaust", "trunk", "boot", "caliper", "brake",
    "rim", "tire", "tyre", "model car", "diecast", "wreck", "crash", "accident",
    "sign", "plaque", "spec", "brochure",
]

BMW_SEARCHES = [
    "BMW M4 G82",
    "BMW M4 F82",
    "BMW M4 G83",
    "BMW M4 F83",
    "BMW M4 Competition",
    "BMW M4 CSL",
    "BMW M4 CS",
    "BMW M4 GTS",
    "BMW M4 coupe",
    "BMW M4 convertible",
    "BMW M4 2021",
    "BMW M4 2022",
    "BMW M4 2023",
    "BMW M4 2024",
    "BMW M4 2025",
    "BMW M4 white",
    "BMW M4 black",
    "BMW M4 blue",
    "BMW M4 green",
    "BMW M4 yellow",
    "BMW M4 red",
    "BMW M4 GT3",
    "BMW M4 GT4",
    "BMW M4 DTM",
    "BMW M4 IAA",
    "BMW M4 Geneva",
]

OTHER_SEARCHES = [
    ("Mercedes-AMG C63", 20),
    ("Audi RS5", 20),
    ("Porsche 911 992", 20),
    ("Ford Mustang GT", 20),
    ("Chevrolet Camaro ZL1", 15),
    ("Chevrolet Corvette C8", 15),
    ("Toyota GR Supra", 20),
    ("Honda Civic Type R", 15),
    ("Nissan GT-R R35", 15),
    ("BMW M3 G80", 20),
    ("BMW M2 G87", 15),
    ("Lamborghini Huracan", 15),
    ("Ferrari 488", 15),
    ("Toyota Corolla", 15),
]

lock = threading.Lock()


def log(msg: str) -> None:
    with lock:
        print(msg, flush=True)


def api_json(params: dict) -> dict:
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                time.sleep(2.0 * (attempt + 1))
                continue
            return {}
        except Exception:
            time.sleep(0.8)
    return {}


def fetch_search_batch(query: str, offset: int, limit: int, is_bmw: bool, seen: set[str]) -> tuple[list[tuple[str, str]], int | None]:
    params = {
        "action": "query",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrlimit": str(limit),
        "gsroffset": str(offset),
        "prop": "imageinfo",
        "iiprop": "url|size|mime",
        "iiurlwidth": "640",
        "format": "json",
    }
    data = api_json(params)
    pages = list(data.get("query", {}).get("pages", {}).values())
    out = []
    for p in pages:
        title = p.get("title", "")
        if not title or title in seen:
            continue
        tl = title.lower()
        if any(w in tl for w in BAD_WORDS):
            continue
        if is_bmw:
            if "m4" not in tl or "bmw" not in tl:
                continue
        else:
            if "m4" in tl:
                continue
        ii = (p.get("imageinfo") or [None])[0]
        if not ii or ii.get("mime") not in ("image/jpeg", "image/png"):
            continue
        w, h = int(ii.get("width", 0)), int(ii.get("height", 0))
        if w < 480 or h < 300:
            continue
        ratio = w / max(h, 1)
        if ratio < 1.05 or ratio > 2.4:
            continue
        url = ii.get("thumburl") or ii.get("url")
        if not url:
            continue
        seen.add(title)
        out.append((title, url))
    nxt = data.get("continue", {}).get("gsroffset")
    return out, (int(nxt) if nxt is not None else None)


def download_one(item: tuple[str, str]) -> tuple[str, str, bytes, int, int, str] | None:
    title, url = item
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=20) as r:
                raw = r.read()
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            w, h = im.size
            if max(w, h) > 640:
                s = 640 / max(w, h)
                im = im.resize((int(round(w * s)), int(round(h * s))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=84, optimize=True)
            data = buf.getvalue()
            sha = hashlib.sha1(data).hexdigest()
            return title, url, data, im.size[0], im.size[1], sha
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except Exception:
            if attempt == 2:
                return None
            time.sleep(0.5)
    return None


def download_batch_streaming(out_dir: Path, meta: list[dict], seen_hashes: set[str], prefix: str, label: str, items: list[tuple[str, str]], target: int, next_id: list[int], pool: ThreadPoolExecutor) -> int:
    if not items or len(meta) >= target:
        return 0
    saved = 0
    futs = [pool.submit(download_one, it) for it in items]
    for fut in as_completed(futs):
        if len(meta) >= target:
            for p in futs:
                p.cancel()
            break
        res = fut.result()
        if not res:
            continue
        title, url, data, w, h, sha = res
        if sha in seen_hashes:
            continue
        seen_hashes.add(sha)
        idx = next_id[0]
        next_id[0] += 1
        fname = f"{prefix}_{idx:04d}.jpg"
        (out_dir / fname).write_bytes(data)
        meta.append({"id": idx, "filename": fname, "label": label, "title": title, "source_url": url, "width": w, "height": h, "sha1": sha})
        saved += 1
    return saved


def main() -> None:
    root = Path(__file__).resolve().parent.parent

    # 1. BMW M4 -> up to 2000
    bmw_dir = root / "dataset" / "bmw_m4"
    bmw_dir.mkdir(parents=True, exist_ok=True)
    mp = bmw_dir / "metadata.json"
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else []
    seen_titles = {m.get("title", "") for m in meta}
    seen_hashes = {m.get("sha1", "") for m in meta if m.get("sha1")}
    next_id = [max((m.get("id", 0) for m in meta), default=0) + 1]
    last_checkpoint = len(meta)

    log(f"[BMW M4] Start: {len(meta)}/{TARGET_BMW}")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for q in BMW_SEARCHES:
            if len(meta) >= TARGET_BMW:
                break
            offset = 0
            pages = 0
            while len(meta) < TARGET_BMW and pages < 4:
                items, nxt = fetch_search_batch(q, offset, 50, True, seen_titles)
                if not items:
                    break
                added = download_batch_streaming(bmw_dir, meta, seen_hashes, "bmw_m4", "bmw_m4", items, TARGET_BMW, next_id, pool)
                pages += 1
                if len(meta) - last_checkpoint >= 50 or len(meta) >= TARGET_BMW:
                    last_checkpoint = len(meta)
                    mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
                    log(f"  [BMW M4] {len(meta)}/{TARGET_BMW} saved (query='{q}' +{added})")
                if nxt is None:
                    break
                offset = nxt
                time.sleep(0.25)

    mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[BMW M4] DONE: {len(meta)}/{TARGET_BMW}")

    # 2. Other cars -> up to 200
    oth_dir = root / "dataset" / "other_cars"
    oth_dir.mkdir(parents=True, exist_ok=True)
    omp = oth_dir / "metadata.json"
    ometa = json.loads(omp.read_text(encoding="utf-8")) if omp.exists() else []
    oseen_titles = {m.get("title", "") for m in ometa}
    oseen_hashes = {m.get("sha1", "") for m in ometa if m.get("sha1")}
    onext_id = [max((m.get("id", 0) for m in ometa), default=0) + 1]

    log(f"[OTHER] Start: {len(ometa)}/{TARGET_OTHER}")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for q, quota in OTHER_SEARCHES:
            if len(ometa) >= TARGET_OTHER:
                break
            items, _ = fetch_search_batch(q, 0, quota + 10, False, oseen_titles)
            if not items:
                continue
            target_now = min(TARGET_OTHER, len(ometa) + quota)
            added = download_batch_streaming(oth_dir, ometa, oseen_hashes, "other", "other_car", items, target_now, onext_id, pool)
            omp.write_text(json.dumps(ometa, indent=2, ensure_ascii=False), encoding="utf-8")
            log(f"  [OTHER] {len(ometa)}/{TARGET_OTHER} saved (query='{q}' +{added})")
            time.sleep(0.3)

    omp.write_text(json.dumps(ometa, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[OTHER] DONE: {len(ometa)}/{TARGET_OTHER}")
    log(f"\nCOMPLETE! BMW M4={len(meta)} | Other cars={len(ometa)}")


if __name__ == "__main__":
    main()
