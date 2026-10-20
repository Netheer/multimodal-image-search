"""Collect CC0 paintings, drawings, prints and photographs from Cleveland."""
import argparse
import hashlib
from http.client import HTTPException
import json
import logging
import os
from pathlib import Path
import shutil
import sys
from urllib.error import URLError
from urllib.parse import urlencode

from PIL import Image

from dataset.collect_met import Client, database, export_manifest, now

LOG = logging.getLogger("collector")
API_URL = "https://openaccess-api.clevelandart.org/api/artworks"
DEFAULT_TYPES = "Painting,Drawing,Print,Photograph"


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def normalize(raw):
    images = raw.get("images") or {}
    asset = images.get("print") or {}
    if not asset.get("url"):
        asset = images.get("web") or {}
    return {
        "isPublicDomain": raw.get("share_license_status") == "CC0",
        "primaryImage": asset.get("url"),
        "title": raw.get("title"),
        "artistDisplayName": "; ".join(c.get("description") or "" for c in raw.get("creators") or []),
        "objectDate": raw.get("creation_date"),
        "objectBeginDate": raw.get("creation_date_earliest"),
        "objectEndDate": raw.get("creation_date_latest"),
        "classification": raw.get("type"), "medium": raw.get("technique"),
        "department": raw.get("department"), "culture": raw.get("culture"),
        "country": None, "tags": None, "objectURL": raw.get("url"),
    }


def import_catalog(client, connection, root, types, refresh=False):
    if refresh:
        connection.execute("DELETE FROM settings WHERE key LIKE 'page:%'")
        connection.commit()
    for kind in sorted(types):
        key = "page:" + kind
        saved = connection.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        if saved and saved[0] == "done":
            continue
        offset = int(saved[0]) if saved else 0
        while True:
            params = {"cc0": 1, "has_image": 1, "type": kind.title(),
                      "limit": 100, "skip": offset}

            cache_key = hashlib.sha256(kind.encode()).hexdigest()[:16]
            page_path = root / "cache" / f"{cache_key}_{offset}.json"
            client.download(API_URL + "?" + urlencode(params), page_path)
            payload = json.loads(page_path.read_text(encoding="utf-8"))
            rows = payload.get("data")
            if not isinstance(rows, list) or "total" not in payload.get("info", {}):
                raise ValueError("Unexpected Cleveland API response; catalog progress was not advanced")
            total = int(payload["info"]["total"])
            if not rows and offset < total:
                raise ValueError("Empty page before end of catalog; retry the same command")
            with connection:
                for raw in rows:
                    if raw.get("type", "").lower() != kind or raw.get("share_license_status") != "CC0":
                        continue
                    connection.execute("""INSERT INTO objects(id,kind,catalog) VALUES (?,?,?)
                        ON CONFLICT(id) DO UPDATE SET kind=excluded.kind, catalog=excluded.catalog""",
                        (int(raw["id"]), raw["type"], json.dumps(raw, ensure_ascii=False)))
                offset += len(rows)
                complete = offset >= total
                connection.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (key, "done" if complete else str(offset)))
            LOG.info("Catalog %s: %s/%s", kind, offset, total)
            if complete:
                break


def collect(client, connection, root, args, types):
    hashes = {}
    for row in connection.execute("SELECT id, record FROM objects WHERE status='done'"):
        record = json.loads(row["record"])
        if not (root / record["file_path"]).exists():
            connection.execute("UPDATE objects SET status='pending' WHERE id=?", (row["id"],))
        else:
            hashes[record["sha256"]] = record["file_path"]
    if args.retry_errors:
        connection.execute("UPDATE objects SET status='pending', error=NULL WHERE status='error'")
    connection.commit()
    ids = [row["id"] for row in connection.execute(
        "SELECT id, kind FROM objects WHERE status='pending' ORDER BY id")
        if any(row["kind"].lower() == kind or row["kind"].lower().startswith(kind + "-") for kind in types)]
    LOG.info("Pending candidates: %s. No download count limit unless --max-items is supplied.", len(ids))
    processed = 0
    consecutive_errors = 0
    for object_id in ids:
        if args.max_items and processed >= args.max_items:
            break
        if shutil.disk_usage(root).free < args.min_free_gb * 1024**3:
            raise OSError(f"Stopped: less than {args.min_free_gb} GiB free disk space")
        raw_path = root / "metadata" / f"cleveland_{object_id}.json"
        image_path = root / "images" / f"cleveland_{object_id}.jpg"
        try:
            raw = json.loads(connection.execute("SELECT catalog FROM objects WHERE id=?", (object_id,)).fetchone()[0])
            write_json(raw_path, raw)
            detail = normalize(raw)
            if not detail.get("isPublicDomain") or not detail.get("primaryImage"):
                connection.execute("UPDATE objects SET status='skipped', error=? WHERE id=?",
                                   ("No public-domain primary image", object_id))
                consecutive_errors = 0
            else:

                if not image_path.exists():
                    client.download(detail["primaryImage"], image_path)
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                    with Image.open(image_path) as image:
                        image.load()
                        width, height = image.size
                        image_format = image.format
                except (OSError, ValueError, SyntaxError):
                    image_path.unlink(missing_ok=True)
                    raise
                with image_path.open("rb") as image_file:
                    digest = hashlib.file_digest(image_file, "sha256").hexdigest()
                relative_path = image_path.relative_to(root).as_posix()
                if digest in hashes and hashes[digest] != relative_path:
                    image_path.unlink()
                    relative_path = hashes[digest]
                else:
                    hashes[digest] = relative_path
                record = {
                    "image_id": f"cleveland_{object_id}", "source": "cleveland", "source_id": object_id,
                    "file_path": relative_path, "sha256": digest, "width": width, "height": height,
                    "format": image_format, "title": detail.get("title"),
                    "artist": detail.get("artistDisplayName"), "date": detail.get("objectDate"),
                    "date_begin": detail.get("objectBeginDate"), "date_end": detail.get("objectEndDate"),
                    "classification": detail.get("classification"), "medium": detail.get("medium"),
                    "department": detail.get("department"), "culture": detail.get("culture"),
                    "country": detail.get("country"), "tags": detail.get("tags"),
                    "museum": "The Cleveland Museum of Art", "license": "CC0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "source_url": detail.get("objectURL"), "image_url": detail["primaryImage"],
                    "image_variant": "print" if ((raw.get("images") or {}).get("print") or {}).get("url") else "web",
                    "downloaded_at": now(), "raw_metadata": raw_path.relative_to(root).as_posix(),
                }
                connection.execute("UPDATE objects SET status='done', record=?, error=NULL WHERE id=?",
                                   (json.dumps(record, ensure_ascii=False), object_id))
                LOG.info("Saved cleveland_%s: %sx%s | %s", object_id, width, height, detail.get("title"))
                consecutive_errors = 0
        except (OSError, URLError, HTTPException, ValueError, SyntaxError) as exc:
            connection.execute("UPDATE objects SET status='error', error=? WHERE id=?", (str(exc), object_id))
            LOG.error("cleveland_%s: %s", object_id, exc)
            consecutive_errors += 1
        connection.commit()
        processed += 1
        if processed % 100 == 0:
            export_manifest(connection, root)
            LOG.info("Processed this run: %s/%s", processed, len(ids))
        if consecutive_errors >= 10:
            raise RuntimeError("10 consecutive errors; stopped. Check collector.log, then use --retry-errors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/cleveland"))
    parser.add_argument("--types", default=DEFAULT_TYPES, help="Comma-separated classification families")
    parser.add_argument("--delay", type=float, default=0.5, help="Minimum seconds between requests")
    parser.add_argument("--max-items", type=int, default=0, help="Optional candidate limit per run; 0 = unlimited")
    parser.add_argument("--min-free-gb", type=float, default=5, help="Stop before filling the disk")
    parser.add_argument("--catalog-only", action="store_true")
    parser.add_argument("--refresh-catalog", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--stats", action="store_true", help="Show local counts, without network requests")
    args = parser.parse_args()
    if args.delay < 0.1 or args.max_items < 0 or args.min_free_gb < 0:
        parser.error("delay must be >= 0.1, max-items and min-free-gb must be >= 0")
    types = {kind.strip().lower() for kind in args.types.split(",") if kind.strip()}
    if not types:
        parser.error("--types must not be empty")
    root = args.output.resolve()
    for directory in (root, root / "images", root / "metadata", root / "cache"):
        directory.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(root / "collector.log", encoding="utf-8")])

    marker = root / "source.json"
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")).get("source") != "cleveland":
        parser.error("Output directory belongs to another source")
    if (root / "state.sqlite").exists() and not marker.exists():
        parser.error("Existing unmarked database: use a separate Cleveland output directory")
    write_json(marker, {"source": "cleveland"})
    connection = database(root)
    code = 0
    try:
        if not args.stats:
            client = Client(args.delay)
            import_catalog(client, connection, root, types, args.refresh_catalog)
            if not args.catalog_only:
                collect(client, connection, root, args, types)
    except KeyboardInterrupt:
        LOG.info("Interrupted. Run the same command to continue.")
        code = 130
    except (OSError, HTTPException, ValueError, RuntimeError) as exc:
        LOG.error("Stopped: %s", exc)
        code = 1
    finally:
        export_manifest(connection, root)
        counts = dict(connection.execute("SELECT status, COUNT(*) FROM objects GROUP BY status"))
        LOG.info("Dataset: %s | Counts: %s", root, counts)
        connection.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
