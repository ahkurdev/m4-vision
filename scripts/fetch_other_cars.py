"""Top up dataset/other_cars/ to 50 diverse non-BMW-M4 cars from Wikimedia Commons categories."""

import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

USER_AGENT = "RustVisionBMWM4Dataset/1.0 (educational assignment; slow polite fetch)"

CATS = [
    ("Category:Audi_RS5", 7),
    ("Category:Porsche_911_(992)", 7),
    ("Category:Ford_Mustang_(sixth_generation)", 7),
    ("Category:Toyota_GR_Supra", 7),
    ("Category:Honda_Civic_(11th_generation)", 6),
    ("Category:Nissan_GT-R_(R35)", 6),
    ("Category:BMW_M3_(G80)", 6),
]

BAD_WORDS = ["interior", "engine", "logo", "emblem", "badge", "wheel", "cockpit", "dashboard", "m4", "toy", "scale", "lego"]


def fetch_cat(cat: str, limit: int = 30) -> list[dict]:
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": cat,
            "gcmtype": "file",
            "gcmlimit": str(limit),
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
            "iiurlwidth": "960",
            "format": "json",
        }
    )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return list(json.loads(resp.read().decode("utf-8")).get("query", {}).get("pages", {}).values())


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "dataset" / "other_cars"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []
    seen_hashes = {m["sha1"] for m in meta}
    seen_titles = {m["title"] for m in meta}

    for cat, quota in CATS:
        print(f"Fetching {cat} (quota {quota})...", flush=True)
        try:
            pages = fetch_cat(cat, 30)
        except Exception as exc:
            print(f"  error: {exc}", flush=True)
            time.sleep(2.0)
            continue

        added = 0
        for p in pages:
            if added >= quota:
                break
            title = p.get("title", "")
            tl = title.lower()
            if title in seen_titles or any(b in tl for b in BAD_WORDS):
                continue
            ii = (p.get("imageinfo") or [None])[0]
            if not ii or ii.get("mime") not in ("image/jpeg", "image/png"):
                continue
            w, h = int(ii.get("width", 0)), int(ii.get("height", 0))
            if w < 500 or h < 320 or not (1.1 <= w / max(h, 1) <= 2.3):
                continue
            url = ii.get("thumburl") or ii.get("url")
            if not url:
                continue
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=25) as r:
                    raw = r.read()
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                iw, ih = img.size
                if max(iw, ih) > 960:
                    s = 960 / max(iw, ih)
                    img = img.resize((int(round(iw * s)), int(round(ih * s))), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=88, optimize=True)
                data = buf.getvalue()
                sha = hashlib.sha1(data).hexdigest()
                if sha in seen_hashes:
                    continue
                seen_hashes.add(sha)
                seen_titles.add(title)
                idx = len(meta) + 1
                slug = cat.replace("Category:", "").split("_")[0].lower()
                fname = f"other_{slug}_{idx:03d}.jpg"
                (out_dir / fname).write_bytes(data)
                meta.append(
                    {
                        "id": idx,
                        "filename": fname,
                        "label": "other_car",
                        "category": cat,
                        "title": title,
                        "source_url": url,
                        "width": img.size[0],
                        "height": img.size[1],
                        "sha1": sha,
                    }
                )
                added += 1
                time.sleep(0.35)
            except Exception:
                time.sleep(0.5)
                continue
        print(f"  added {added}/{quota} (total: {len(meta)})", flush=True)
        time.sleep(1.2)

    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE! Total other_cars: {len(meta)}", flush=True)


if __name__ == "__main__":
    main()
