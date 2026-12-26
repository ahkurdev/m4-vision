"""Fast scraper expanding dataset/bmw_m4/ to 2000 photos & dataset/other_cars/ to 200 photos."""

import hashlib
import io
import json
import re
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

TARGET_BMW = 2000
TARGET_OTHER = 200
MAX_WORKERS = 12

BMW_QUERIES = [
    "BMW M4 G82 coupe front",
    "BMW M4 G82 white studio",
    "BMW M4 G82 isolated white background",
    "BMW M4 G82 side view",
    "BMW M4 G82 rear view",
    "BMW M4 G82 3/4 view",
    "BMW M4 G82 black",
    "BMW M4 G82 blue",
    "BMW M4 G82 isle of man green",
    "BMW M4 G82 sao paulo yellow",
    "BMW M4 G82 toronto red",
    "BMW M4 G82 brooklyn grey",
    "BMW M4 G82 frozen grey",
    "BMW M4 G82 dravit grey",
    "BMW M4 G82 competition 2021",
    "BMW M4 G82 competition 2022",
    "BMW M4 G82 competition 2023",
    "BMW M4 G82 competition 2024",
    "BMW M4 G82 LCI 2025",
    "BMW M4 G82 LCI 2026",
    "BMW M4 G83 convertible",
    "BMW M4 G83 white",
    "BMW M4 F82 coupe",
    "BMW M4 F82 white",
    "BMW M4 F82 black",
    "BMW M4 F82 yas marina blue",
    "BMW M4 F82 austin yellow",
    "BMW M4 F82 sakhir orange",
    "BMW M4 F82 competition",
    "BMW M4 F82 rear view",
    "BMW M4 F82 side profile",
    "BMW M4 F83 convertible",
    "BMW M4 CS 2018",
    "BMW M4 CS 2024",
    "BMW M4 CS 2025",
    "BMW M4 CSL 2023",
    "BMW M4 CSL white",
    "BMW M4 CSL black",
    "BMW M4 GTS 2016",
    "BMW M4 GT4",
    "BMW M4 GT3",
    "BMW M4 DTM",
    "BMW M4 coupe stock photo",
    "BMW M4 dealership photo",
    "BMW M4 street spotted",
    "BMW M4 parked",
    "BMW M4 rolling shot",
    "BMW M4 widebody",
    "BMW M4 tuned",
    "BMW M4 carbon package",
    "BMW M4 exterior photo",
    "BMW M4 showroom",
    "BMW M4 press photo",
    "BMW M4 4k photo",
    "BMW M4 headlight front",
    "BMW M4 angle view",
    "BMW M4 xDrive competition",
    "BMW M4 manual coupe",
    "BMW M4 orange",
    "BMW M4 purple",
    "BMW M4 silver",
    "BMW M4 green",
    "BMW M4 coupe 2020",
    "BMW M4 coupe 2017",
    "BMW M4 coupe 2015",
    "BMW M4 coupe 2016",
    "BMW M4 coupe 2019",
    "BMW M4 coupe 2018",
]

OTHER_QUERIES = [
    ("Mercedes-AMG C63 coupe exterior", 16),
    ("Audi RS5 coupe exterior", 16),
    ("Porsche 911 Carrera 992 exterior", 16),
    ("Ford Mustang GT coupe exterior", 15),
    ("Chevrolet Camaro ZL1 exterior", 12),
    ("Chevrolet Corvette C8 exterior", 12),
    ("Toyota GR Supra exterior", 15),
    ("Honda Civic Type R exterior", 12),
    ("Nissan GT-R R35 exterior", 12),
    ("BMW M3 G80 sedan exterior", 16),
    ("BMW M2 G87 coupe exterior", 12),
    ("BMW M5 F90 sedan exterior", 12),
    ("BMW 3 Series G20 sedan exterior", 10),
    ("Lamborghini Huracan exterior", 10),
    ("Ferrari 488 GTB exterior", 10),
    ("Toyota Corolla sedan exterior", 10),
    ("Subaru WRX sedan exterior", 10),
    ("Mazda MX-5 Miata ND exterior", 10),
]

BAD_URL_PARTS = [
    "logo", "icon", "avatar", "interior", "dashboard", "steering", "cockpit",
    "engine", "wheel-only", "badge", "emblem", "keychain", "toy", "lego",
    "diecast", "miniature", "gta", "sketch", "blueprint", "diagram", "svg",
]

lock = threading.Lock()


def log(msg: str) -> None:
    with lock:
        print(msg, flush=True)


def bing_search_urls(query: str, first: int = 1, count: int = 35) -> list[str]:
    u = (
        "https://www.bing.com/images/async?q="
        + urllib.parse.quote(query)
        + f"&first={first}&count={count}&adlt=moderate"
    )
    try:
        req = urllib.request.Request(u, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
        html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8", "ignore")
        if "captcha" in html.lower() and "murl" not in html:
            log(f"  [WARN] Challenge detected on query '{query}', skipping.")
            return []
        raw_urls = re.findall(r"murl&quot;:&quot;(https?://[^&]+?)&quot;", html)
        out = []
        for url in raw_urls:
            ul = url.lower()
            if any(b in ul for b in BAD_URL_PARTS):
                continue
            out.append(url)
        return out
    except Exception:
        return []


def download_image(url: str) -> tuple[str, bytes, int, int, str] | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": "https://www.bing.com/"})
        with urllib.request.urlopen(req, timeout=10) as r:
            ctype = (r.headers.get("Content-Type") or "").lower()
            if "image" not in ctype and not url.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                return None
            raw = r.read(6 * 1024 * 1024)
        if len(raw) < 6000:
            return None
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = im.size
        if w < 360 or h < 220:
            return None
        ratio = w / max(h, 1)
        if ratio < 0.85 or ratio > 2.6:
            return None
        if max(w, h) > 640:
            s = 640 / max(w, h)
            im = im.resize((int(round(w * s)), int(round(h * s))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=84, optimize=True)
        data = buf.getvalue()
        sha = hashlib.sha1(data).hexdigest()
        return url, data, im.size[0], im.size[1], sha
    except Exception:
        return None


def scrape_group(
    out_dir: Path,
    prefix: str,
    label: str,
    target: int,
    queries: list[tuple[str, int]],
    pages_per_query: int,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    mp = out_dir / "metadata.json"
    meta: list[dict] = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else []
    seen_urls = {m.get("source_url", "") for m in meta}
    seen_hashes = {m.get("sha1", "") for m in meta if m.get("sha1")}
    next_id = max((m.get("id", 0) for m in meta), default=0) + 1
    last_ckpt = len(meta)

    log(f"[{label}] Start: {len(meta)}/{target}")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for query, quota in queries:
            if len(meta) >= target:
                break
            q_saved = 0
            q_cap = min(quota, target - len(meta))
            for pg in range(pages_per_query):
                if q_saved >= q_cap or len(meta) >= target:
                    break
                urls = bing_search_urls(query, first=1 + pg * 35, count=35)
                fresh = []
                for u in urls:
                    if u not in seen_urls:
                        seen_urls.add(u)
                        fresh.append(u)
                if not fresh:
                    continue
                futs = [pool.submit(download_image, u) for u in fresh]
                for fut in as_completed(futs):
                    if q_saved >= q_cap or len(meta) >= target:
                        for p in futs:
                            p.cancel()
                        break
                    res = fut.result()
                    if not res:
                        continue
                    url, data, w, h, sha = res
                    if sha in seen_hashes:
                        continue
                    seen_hashes.add(sha)
                    fname = f"{prefix}_{next_id:04d}.jpg"
                    (out_dir / fname).write_bytes(data)
                    meta.append(
                        {
                            "id": next_id,
                            "filename": fname,
                            "label": label,
                            "title": f"{query} #{next_id}",
                            "source_url": url,
                            "width": w,
                            "height": h,
                            "sha1": sha,
                        }
                    )
                    next_id += 1
                    q_saved += 1
                if len(meta) - last_ckpt >= 100 or len(meta) >= target:
                    last_ckpt = len(meta)
                    mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
                    log(f"  [{label}] {len(meta)}/{target} saved (latest: '{query}')")
                time.sleep(0.15)

    mp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[{label}] DONE: {len(meta)}/{target}")
    return len(meta)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    bmw_q = [(q, 55) for q in BMW_QUERIES]
    n_bmw = scrape_group(root / "dataset" / "bmw_m4", "bmw_m4", "bmw_m4", TARGET_BMW, bmw_q, pages_per_query=2)
    n_other = scrape_group(root / "dataset" / "other_cars", "other", "other_car", TARGET_OTHER, OTHER_QUERIES, pages_per_query=1)
    log(f"\nALL DONE! BMW M4={n_bmw} | Other cars={n_other}")


if __name__ == "__main__":
    main()
