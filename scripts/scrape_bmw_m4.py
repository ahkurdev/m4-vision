"""Scrape 100 verified BMW M4 photos + 50 negative car photos from Wikimedia Commons API."""

import hashlib
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

USER_AGENT = "RustVisionBMWM4Dataset/1.0 (https://github.com/example/rust-vision; educational assignment)"

BMW_QUERIES = [
    ("Category:BMW_M4_(G82)", "cat"),
    ("Category:BMW_M4_(F82)", "cat"),
    ("Category:BMW_M4_(G83)", "cat"),
    ("Category:BMW_M4_Competition", "cat"),
    ("Category:BMW_M4_CSL", "cat"),
    ("Category:BMW_M4_GTS", "cat"),
    ("BMW M4 coupe exterior", "search"),
    ("BMW M4 G82", "search"),
    ("BMW M4 F82", "search"),
]

OTHER_CAR_QUERIES = [
    ("Mercedes-AMG C63 coupe", 6),
    ("Audi RS5 coupe", 6),
    ("Porsche 911 Carrera", 6),
    ("Ford Mustang GT", 6),
    ("Honda Civic sedan", 6),
    ("Toyota GR Supra", 6),
    ("Nissan GT-R R35", 5),
    ("Toyota Corolla sedan", 5),
    ("Lamborghini Huracan", 4),
]

BAD_TITLE_WORDS = [
    "interior",
    "engine",
    "wheel",
    "logo",
    "badge",
    "emblem",
    "cockpit",
    "dashboard",
    "steering",
    "seat",
    "motor",
    "drawing",
    "diagram",
    "scale",
    "toy",
    "lego",
    "gta",
    "game",
    "forza",
    "sketch",
    "poster",
    "key",
    "headlight",
    "taillight",
    "exhaust",
    "trunk",
    "boot",
    "caliper",
    "brake",
    "rim",
    "tire",
    "tyre",
    "model car",
    "diecast",
    "wreck",
    "crash",
    "accident",
]


def api_get_json(params: dict) -> dict:
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return resp.read()


def list_category_files(cat_title: str, limit: int = 80) -> list[dict]:
    data = api_get_json(
        {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": cat_title,
            "gcmtype": "file",
            "gcmlimit": str(limit),
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
            "iiurlwidth": "960",
            "format": "json",
        }
    )
    return list(data.get("query", {}).get("pages", {}).values())


def search_files(query: str, limit: int = 50) -> list[dict]:
    data = api_get_json(
        {
            "action": "query",
            "generator": "search",
            "gsrnamespace": "6",
            "gsrsearch": f"{query} filetype:bitmap",
            "gsrlimit": str(limit),
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
            "iiurlwidth": "960",
            "format": "json",
        }
    )
    return list(data.get("query", {}).get("pages", {}).values())


def is_good_page(page: dict, must_contain: list[str] | None = None, forbid_words: list[str] | None = None) -> tuple[bool, str, str, int, int]:
    title = page.get("title", "")
    tl = title.lower()
    if any(w in tl for w in BAD_TITLE_WORDS):
        return False, "", "", 0, 0
    if forbid_words and any(w in tl for w in forbid_words):
        return False, "", "", 0, 0
    if must_contain and not all(w in tl for w in must_contain):
        return False, "", "", 0, 0

    ii_list = page.get("imageinfo") or []
    if not ii_list:
        return False, "", "", 0, 0
    ii = ii_list[0]
    mime = ii.get("mime", "")
    if mime not in ("image/jpeg", "image/png"):
        return False, "", "", 0, 0

    w = int(ii.get("width", 0))
    h = int(ii.get("height", 0))
    if w < 500 or h < 320:
        return False, "", "", 0, 0
    ratio = w / max(h, 1)
    if ratio < 1.1 or ratio > 2.3:
        return False, "", "", 0, 0

    url = ii.get("thumburl") or ii.get("url") or ""
    if not url:
        return False, "", "", 0, 0
    return True, title, url, w, h


def save_resized_jpeg(raw: bytes, out_path: Path, max_side: int = 960) -> tuple[int, int, str]:
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88, optimize=True)
    data = buf.getvalue()
    out_path.write_bytes(data)
    return img.size[0], img.size[1], hashlib.sha1(data).hexdigest()


def collect_bmw(out_dir: Path, target: int = 100) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen_titles: set[str] = set()
    seen_hashes: set[str] = set()
    meta: list[dict] = []

    for q, kind in BMW_QUERIES:
        if len(meta) >= target:
            break
        print(f"[BMW] Fetching {kind}: {q}", flush=True)
        try:
            pages = list_category_files(q, 80) if kind == "cat" else search_files(q, 50)
        except Exception as exc:
            print(f"  query error: {exc}", flush=True)
            continue

        for page in pages:
            if len(meta) >= target:
                break
            ok, title, url, _, _ = is_good_page(page, must_contain=["m4"])
            if not ok or title in seen_titles:
                continue
            if "bmw" not in title.lower():
                continue
            seen_titles.add(title)
            try:
                raw = download_bytes(url)
                idx = len(meta) + 1
                filename = f"bmw_m4_{idx:03d}.jpg"
                out_path = out_dir / filename
                w, h, sha = save_resized_jpeg(raw, out_path)
                if sha in seen_hashes:
                    out_path.unlink(missing_ok=True)
                    continue
                seen_hashes.add(sha)
                meta.append(
                    {
                        "id": idx,
                        "filename": filename,
                        "label": "bmw_m4",
                        "title": title,
                        "source_url": url,
                        "width": w,
                        "height": h,
                        "sha1": sha,
                    }
                )
                if idx % 10 == 0 or idx == target:
                    print(f"  saved {idx}/{target}", flush=True)
                time.sleep(0.12)
            except Exception as exc:
                print(f"  skip {title}: {exc}", flush=True)
                continue

    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def collect_other_cars(out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen_titles: set[str] = set()
    seen_hashes: set[str] = set()
    meta: list[dict] = []

    for q, quota in OTHER_CAR_QUERIES:
        print(f"[OTHER] Fetching: {q} (quota {quota})", flush=True)
        try:
            pages = search_files(q, 40)
        except Exception as exc:
            print(f"  query error: {exc}", flush=True)
            continue

        added = 0
        for page in pages:
            if added >= quota:
                break
            ok, title, url, _, _ = is_good_page(page, forbid_words=["m4", "bmw m4"])
            if not ok or title in seen_titles:
                continue
            seen_titles.add(title)
            try:
                raw = download_bytes(url)
                idx = len(meta) + 1
                slug = q.lower().split()[0]
                filename = f"other_{slug}_{idx:03d}.jpg"
                out_path = out_dir / filename
                w, h, sha = save_resized_jpeg(raw, out_path)
                if sha in seen_hashes:
                    out_path.unlink(missing_ok=True)
                    continue
                seen_hashes.add(sha)
                meta.append(
                    {
                        "id": idx,
                        "filename": filename,
                        "label": "other_car",
                        "query": q,
                        "title": title,
                        "source_url": url,
                        "width": w,
                        "height": h,
                        "sha1": sha,
                    }
                )
                added += 1
                time.sleep(0.12)
            except Exception:
                continue
        print(f"  added {added}/{quota} (total other: {len(meta)})", flush=True)

    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    bmw_meta = collect_bmw(root / "dataset" / "bmw_m4", target=100)
    other_meta = collect_other_cars(root / "dataset" / "other_cars")
    print(f"\nDONE! BMW M4: {len(bmw_meta)} photos | Other cars: {len(other_meta)} photos", flush=True)
    if len(bmw_meta) < 100:
        sys.exit(2)


if __name__ == "__main__":
    main()
