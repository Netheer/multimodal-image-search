from __future__ import annotations

import argparse
import csv
import hashlib
from http.client import HTTPException, InvalidURL
import json
import logging
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import Request, urlopen

from PIL import Image

CATALOG_URL = "https://media.githubusercontent.com/media/metmuseum/openaccess/master/MetObjects.csv"
API_URL = "https://collectionapi.metmuseum.org/public/collection/v1/objects/"
DEFAULT_TYPES = "Paintings,Drawings,Prints,Photographs"
LOG = logging.getLogger("collector")


def now():
    return datetime.now(timezone.utc).isoformat()


class Client:
    def __init__(self, delay=0.5):
        self.delay = delay
        self.last_request = 0.0

    def download(self, url: str, destination: Path):


        parts = urlsplit(url)
        url = urlunsplit((parts.scheme, parts.netloc,
                         quote(parts.path, safe="/%:@!$&'()*+,;=-._~"),
                         quote(parts.query, safe="%=&+/:?@!$'()*+,;~-._"), ""))
        temporary = destination.with_suffix(destination.suffix + ".part")
        for attempt in range(5):
            time.sleep(max(0, self.delay - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            try:
                request = Request(url, headers={"User-Agent": "StudentArtDatasetCollector/1.0"})
                with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
                    expected = response.headers.get("Content-Length")
                    downloaded = 0
                    next_report = 50 * 1024 * 1024
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                        downloaded += len(chunk)
                        if downloaded >= next_report:
                            LOG.info("Downloading %s: %.0f MiB", destination.name, downloaded / 1024**2)
                            next_report += 50 * 1024 * 1024
                    if expected and downloaded != int(expected):
                        raise OSError(f"Incomplete response: {downloaded}/{expected} bytes")
                os.replace(temporary, destination)
                return
            except (OSError, URLError, HTTPException) as exc:
                temporary.unlink(missing_ok=True)
                if isinstance(exc, InvalidURL):
                    raise
                if isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                    raise
                if attempt == 4:
                    raise
                wait = 2 ** (attempt + 1)
                if isinstance(exc, HTTPError):
                    retry_after = exc.headers.get("Retry-After", "")
                    if retry_after.isdigit():
                        wait = max(wait, int(retry_after))
                LOG.warning("Request failed (%s); retry in %ss", exc, wait)
                time.sleep(wait)


def database(root):
    connection = sqlite3.connect(root / "state.sqlite")
    connection.row_factory = sqlite3.Row
    connection.execute("""CREATE TABLE IF NOT EXISTS objects (
        id INTEGER PRIMARY KEY, kind TEXT NOT NULL, catalog TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending', record TEXT, error TEXT)""")
    connection.execute("CREATE INDEX IF NOT EXISTS objects_status ON objects(status)")
    connection.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)")
    connection.commit()
    return connection


def import_catalog(client, connection, root, types, refresh=False):
    path = root / "cache" / "MetObjects.csv"
    signature = json.dumps(sorted(types))
    imported = connection.execute("SELECT value FROM settings WHERE key='catalog_types'").fetchone()
    if not refresh and imported and imported[0] == signature:
        return
    if refresh or not path.exists():
        LOG.info("Downloading the official catalog (large CSV, cached for later runs)")
        client.download(CATALOG_URL, path)
    csv.field_size_limit(10_000_000)
    count = 0
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"Object ID", "Is Public Domain", "Classification"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Unexpected catalog format; delete cache/MetObjects.csv and retry")
        for row in reader:
            if row["Is Public Domain"].strip().lower() != "true":
                continue

            classification = row["Classification"].strip()
            if not any(classification.lower() == kind or
                       classification.lower().startswith(kind + "-") for kind in types):
                continue
            connection.execute("""INSERT INTO objects(id, kind, catalog) VALUES (?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET kind=excluded.kind, catalog=excluded.catalog""",
                (int(row["Object ID"]), classification, json.dumps(row, ensure_ascii=False)))
            count += 1
            if count % 5000 == 0:
                connection.commit()
    connection.execute("INSERT OR REPLACE INTO settings VALUES ('catalog_types', ?)", (signature,))
    connection.commit()
    LOG.info("Catalog imported: %s public-domain candidates (some have no downloadable image)", count)


def export_manifest(connection, root):
    path = root / "manifest.jsonl"
    temporary = path.with_suffix(".jsonl.part")
    with temporary.open("w", encoding="utf-8") as target:
        for row in connection.execute("SELECT record FROM objects WHERE status='done' ORDER BY id"):
            target.write(row[0] + "\n")
    os.replace(temporary, path)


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
        raw_path = root / "metadata" / f"met_{object_id}.json"
        image_path = root / "images" / f"met_{object_id}.jpg"
        try:
            if not raw_path.exists():
                client.download(API_URL + str(object_id), raw_path)
            try:
                detail = json.loads(raw_path.read_text(encoding="utf-8"))
            except (ValueError, UnicodeError):
                raw_path.unlink(missing_ok=True)
                raise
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
                    "image_id": f"met_{object_id}", "source": "met", "source_id": object_id,
                    "file_path": relative_path, "sha256": digest, "width": width, "height": height,
                    "format": image_format, "title": detail.get("title"),
                    "artist": detail.get("artistDisplayName"), "date": detail.get("objectDate"),
                    "date_begin": detail.get("objectBeginDate"), "date_end": detail.get("objectEndDate"),
                    "classification": detail.get("classification"), "medium": detail.get("medium"),
                    "department": detail.get("department"), "culture": detail.get("culture"),
                    "country": detail.get("country"), "tags": detail.get("tags"),
                    "museum": "The Metropolitan Museum of Art", "license": "CC0",
                    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "source_url": detail.get("objectURL"), "image_url": detail["primaryImage"],
                    "downloaded_at": now(), "raw_metadata": raw_path.relative_to(root).as_posix(),
                }
                connection.execute("UPDATE objects SET status='done', record=?, error=NULL WHERE id=?",
                                   (json.dumps(record, ensure_ascii=False), object_id))
                LOG.info("Saved met_%s: %sx%s | %s", object_id, width, height, detail.get("title"))
                consecutive_errors = 0
        except (OSError, URLError, HTTPException, ValueError, SyntaxError) as exc:
            connection.execute("UPDATE objects SET status='error', error=? WHERE id=?", (str(exc), object_id))
            LOG.error("met_%s: %s", object_id, exc)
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
    parser.add_argument("--output", type=Path, default=Path("data/met"))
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
