import argparse
from collections import defaultdict
from contextlib import closing
import csv
import errno
import hashlib
import html
from http.client import HTTPException
import json
import logging
import msvcrt
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from urllib.parse import quote, urlencode

from PIL import Image

from dataset.collect_cleveland import write_json
from dataset.collect_met import Client, database, export_manifest, now


LOG = logging.getLogger("collector")
NGA_DATA = "https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/"
NGA_POLICY = "https://www.nga.gov/artworks/free-images-and-open-access"
COMMONS = "https://commons.wikimedia.org/w/api.php"
PD_MARK = "https://creativecommons.org/publicdomain/mark/1.0/"
CC0 = "https://creativecommons.org/publicdomain/zero/1.0/"
MUSEUMS = {"nga": "National Gallery of Art", "rijksmuseum": "Rijksmuseum", "paris_musees": "Paris Musées"}
COMMONS_COLLECTIONS = {
    "rijksmuseum": (
        "Paintings in the Rijksmuseum Amsterdam",
        "Paintings in the Rijksmuseum Amsterdam by genre",
        "Dutch Golden Age paintings in the Rijksmuseum Amsterdam by artist",
        "Dutch 19th-century paintings in the Rijksmuseum Amsterdam by artist",
    ),
    "paris_musees": (
        "Paintings in Musée Carnavalet",
        "Paintings in the Musée des beaux-arts de la ville de Paris",
    ),
}


def cached_csv(client, root, name):
    path = root / "cache" / (name + ".csv")
    if not path.exists():
        LOG.info("Downloading NGA catalog: %s", path.name)
        client.download(NGA_DATA + path.name, path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            yield {key.lower(): value for key, value in row.items()}


def nga_candidates(client, root):
    csv.field_size_limit(10_000_000)
    paintings = {
        row["objectid"]: row for row in cached_csv(client, root, "objects")
        if row["classification"].strip().casefold() in ("painting", "paintings")
    }
    tags = defaultdict(set)
    for row in cached_csv(client, root, "objects_terms"):
        if row["objectid"] in paintings and row["termtype"] in ("Keyword", "Theme"):
            tags[row["objectid"]].add(row["term"])
    seen = set()
    for image in cached_csv(client, root, "published_images"):
        object_id = image["depictstmsobjectid"]
        iiif = image["iiifurl"].strip()
        if (object_id not in paintings or object_id in seen or image["openaccess"] != "1"
                or image["viewtype"].strip().casefold() != "primary" or not iiif.startswith("https://")):
            continue
        seen.add(object_id)
        work = paintings[object_id]
        image_url = iiif.rstrip("/") + "/full/!1600,1600/0/default.jpg"
        yield int(object_id), {
            "title": work["title"], "artist": work.get("attribution"), "date": work.get("displaydate"),
            "medium": work.get("medium"), "tags": [{"term": tag} for tag in sorted(tags[object_id]) if tag],
            "source_url": f"https://www.nga.gov/collection/art-object-page.{object_id}.html",
            "image_url": image_url, "license": "NGA Open Access", "license_url": NGA_POLICY,
            "raw": {"object": work, "image": image},
        }


def plain(value):
    return html.unescape(re.sub(r"<[^>]+>", " ", value or "")).strip()


def commons_candidate(page):
    info = (page.get("imageinfo") or [{}])[0]
    if info.get("mime") != "image/jpeg":
        return None
    meta = info.get("extmetadata", {})
    fields = {name: data.get("value", "") for name, data in meta.items()}
    license_name = fields.get("LicenseShortName", "").strip().casefold()
    if license_name in ("public domain", "public domain mark", "pdm"):
        license_label, license_url = "Public Domain", PD_MARK
    elif license_name in ("cc0", "cc0 1.0", "cc-zero"):
        license_label, license_url = "CC0", CC0
    else:
        return None
    page_title = page["title"]
    if re.search(r"\((?:cropped|detail|détail|verso|back)\)|\b(?:achterkant|revers de la peinture)\b",
                 page_title, re.I):
        return None
    image_url = info.get("thumburl") or info["url"]
    return page["pageid"], {
        "title": plain(fields.get("ObjectName")) or Path(page_title.removeprefix("File:")).stem,
        "artist": plain(fields.get("Artist")),
        "date": plain(fields.get("DateTimeOriginal")),
        "source_url": info.get("descriptionurl") or (
            "https://commons.wikimedia.org/wiki/" + quote(page_title.replace(" ", "_"))),
        "image_url": image_url, "license": license_label, "license_url": license_url,
        "raw": page,
    }


def add_candidates(connection, candidates):
    connection.executemany(
        "INSERT OR IGNORE INTO objects(id, kind, catalog) VALUES (?, 'Painting', ?)",
        ((object_id, json.dumps(record, ensure_ascii=False)) for object_id, record in candidates),
    )


def import_catalog(client, root, connection, source):
    if source == "nga":
        if not connection.execute("SELECT 1 FROM settings WHERE key='nga_imported'").fetchone():
            with connection:
                add_candidates(connection, nga_candidates(client, root))
                connection.execute("INSERT INTO settings VALUES ('nga_imported', 'done')")
        return

    for category in COMMONS_COLLECTIONS[source]:
        key = "commons:" + category
        cursor = connection.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        continuation = json.loads(cursor[0]) if cursor else {}
        while continuation is not None:
            params = {
                "action": "query", "format": "json", "formatversion": 2, "maxlag": 5,
                "generator": "search", "gsrsearch": f'deepcat:"{category}"',
                "gsrnamespace": 6, "gsrlimit": 20, "prop": "imageinfo",
                "iiprop": "url|mime|extmetadata", "iiurlwidth": 1280,
                "iiextmetadatafilter": "LicenseShortName|ObjectName|Artist|DateTimeOriginal|Credit|Restrictions",
            }
            params.update(continuation)
            page_path = root / "cache" / "commons-page.json"
            client.download(COMMONS + "?" + urlencode(params), page_path)
            payload = json.loads(page_path.read_text(encoding="utf-8"))
            if "error" in payload:
                raise ValueError(f"Commons API: {payload['error']}")
            pages = payload.get("query", {}).get("pages", [])
            candidates = [candidate for page in pages if (candidate := commons_candidate(page))]
            continuation = payload.get("continue")
            with connection:
                add_candidates(connection, candidates)
                connection.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)",
                                   (key, json.dumps(continuation)))
            count = connection.execute("SELECT COUNT(*) FROM objects").fetchone()[0]
            LOG.info("Catalog %s: %s eligible files so far", category, count)


def save_image(client, root, source, object_id, candidate, hashes):
    image_id = f"{source}_{object_id}"
    raw_path = root / "metadata" / (image_id + ".json")
    image_path = root / "images" / (image_id + ".jpg")
    write_json(raw_path, candidate["raw"])
    if not image_path.exists():
        client.download(candidate["image_url"], image_path)
    try:
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            image.load()
            width, height = image.size
            image_format = image.format
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        image_path.unlink(missing_ok=True)
        raise
    with image_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    relative_path = image_path.relative_to(root).as_posix()
    if digest in hashes and hashes[digest] != relative_path:
        image_path.unlink()
        relative_path = hashes[digest]
    hashes[digest] = relative_path

    record = {name: value for name, value in candidate.items() if name != "raw"}
    record.update(image_id=image_id, source=source, source_id=object_id, file_path=relative_path,
                  sha256=digest, width=width, height=height, format=image_format,
                  classification="Painting", museum=MUSEUMS[source], downloaded_at=now(),
                  raw_metadata=raw_path.relative_to(root).as_posix())
    return record


def collect(client, root, connection, args):
    hashes = {}
    with connection:
        for row in connection.execute("SELECT id, record FROM objects WHERE status='done'").fetchall():
            record = json.loads(row["record"])
            if (root / record["file_path"]).is_file():
                hashes[record["sha256"]] = record["file_path"]
            else:
                connection.execute("UPDATE objects SET status='pending' WHERE id=?", (row["id"],))
    rows = connection.execute(
        """SELECT id, catalog FROM objects WHERE status IN ('pending', 'error')
           ORDER BY status = 'error', id LIMIT ?""",
        (args.max_items or -1,),
    ).fetchall()
    LOG.info("Queued for download: %s", len(rows))
    failures = 0
    for index, row in enumerate(rows, 1):
        if shutil.disk_usage(root).free < args.min_free_gib * 1024**3:
            raise OSError(f"Less than {args.min_free_gib} GiB free")
        object_id = row["id"]
        try:
            candidate = json.loads(row["catalog"])
            record = save_image(client, root, args.source, object_id, candidate, hashes)
            with connection:
                connection.execute("UPDATE objects SET status='done', record=?, error=NULL WHERE id=?",
                                   (json.dumps(record, ensure_ascii=False), object_id))
            duplicate = Path(record["file_path"]).stem != record["image_id"]
            LOG.info("[%s/%s] OK %s | %sx%s | %s%s", index, len(rows), record["image_id"],
                     record["width"], record["height"], record["title"],
                     " (exact duplicate; existing file reused)" if duplicate else "")
            failures = 0
        except (OSError, HTTPException, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            with connection:
                connection.execute("UPDATE objects SET status='error', error=? WHERE id=?", (str(exc), object_id))
            LOG.error("[%s/%s] ERROR %s_%s | %s", index, len(rows), args.source, object_id, exc)
            failures += 1
        if index % 50 == 0:
            export_manifest(connection, root)
            LOG.info("Processed this run: %s/%s", index, len(rows))
        if failures >= 10:
            raise RuntimeError("10 consecutive download errors. Rerun to continue.")


def collector_active(root):
    try:
        with (root / "collector.lock").open("rb") as lock:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBRLCK, 1)
    except FileNotFoundError:
        return False
    except OSError as exc:
        if exc.errno != errno.EACCES:
            raise
        return True
    return False


def show_new_results(source, root, seen=None):
    path = root / "state.sqlite"
    if not path.is_file():
        return {}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("BEGIN")
        results = dict(connection.execute("SELECT id, status FROM objects WHERE status IN ('done', 'error')"))
        if seen is None:
            print(f"[{source}] Attached | {sum(status == 'done' for status in results.values())} processed")
            return results
        for object_id, status in results.items():
            if seen.get(object_id) == status:
                continue
            record, error = connection.execute("SELECT record, error FROM objects WHERE id=?",
                                               (object_id,)).fetchone()
            if status == "done":
                work = json.loads(record)
                print(f"[{source}] OK {work['image_id']} | {work['width']}x{work['height']} | {work['title']}")
            else:
                print(f"[{source}] ERROR {source}_{object_id} | {error}")
    return results


def show_new_log(source, path, offset, attached):
    try:
        with path.open("rb") as log:
            log.seek(offset)
            for raw in log:
                if not raw.endswith(b"\n"):
                    break
                offset += len(raw)
                line = raw.decode("utf-8", errors="replace").rstrip()
                if not (attached and re.search(r"\[\d+/\d+\] (OK|ERROR) ", line)):
                    print(f"[{source}] {line}")
    except FileNotFoundError:
        pass
    return offset


def watch_downloads(args, delay):
    output = args.output_root.resolve()
    sources = MUSEUMS if args.source == "all" else (args.source,)
    workers = {}
    attached_results = {}
    offsets = {}
    sys.stdout.reconfigure(errors="backslashreplace", line_buffering=True)
    for source in sources:
        root = output / source
        log = root / "collector.log"
        offsets[source] = log.stat().st_size if log.is_file() else 0
        if collector_active(root):
            attached_results[source] = show_new_results(source, root)
            workers[source] = None
        else:
            command = [sys.executable, '-m', 'dataset.collect_painting_museums', source,
                       "--output-root", str(output), "--max-items", str(args.max_items),
                       "--min-free-gib", str(args.min_free_gib)]
            if args.delay is not None:
                command += ["--delay", str(delay)]
            worker = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL, creationflags=subprocess.DETACHED_PROCESS
                                      | subprocess.CREATE_NEW_PROCESS_GROUP)
            workers[source] = worker
            print(f"[{source}] Started | PID {worker.pid} | {log}")
    try:
        while workers:
            for source, worker in list(workers.items()):
                root = output / source
                attached = source in attached_results
                active = collector_active(root) if attached else worker.poll() is None
                offsets[source] = show_new_log(source, root / "collector.log", offsets[source], attached)
                if attached:
                    attached_results[source] = show_new_results(source, root, attached_results[source])
                if not active:
                    if worker is not None and worker.returncode:
                        print(f"[{source}] Exit code {worker.returncode} | {root / 'collector.log'}")
                    del workers[source]
            if workers:
                time.sleep(1)
    except KeyboardInterrupt:
        print("Stopped watching. Downloads continue in the background.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=(*MUSEUMS, "all"))
    parser.add_argument("--console", action="store_true", help="Start or watch downloads in this console")
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument("--max-items", type=int, default=0, help="Maximum image attempts per run (0 = all)")
    parser.add_argument("--min-free-gib", type=float, default=20)
    parser.add_argument("--delay", type=float, help="Seconds between requests (NGA: 1, Wikimedia: 4)")
    args = parser.parse_args()
    delay = args.delay if args.delay is not None else (1 if args.source == "nga" else 4)
    if delay < 0.5 or args.max_items < 0 or args.min_free_gib < 0:
        parser.error("delay must be at least 0.5; other limits must be nonnegative")
    if args.console:
        return watch_downloads(args, delay)
    if args.source == "all":
        parser.error("'all' requires --console")
    root = args.output_root.resolve() / args.source
    for folder in ("cache", "metadata", "images"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    with (root / "collector.lock").open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            print(f"{args.source}: collector already running")
            return 1
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            handlers=[logging.FileHandler(root / "collector.log", encoding="utf-8"),
                                      logging.StreamHandler()])
        LOG.info("Starting %s", MUSEUMS[args.source])
        connection = database(root)
        try:
            client = Client(delay)
            import_catalog(client, root, connection, args.source)
            collect(client, root, connection, args)
            return 0
        except KeyboardInterrupt:
            LOG.info("Interrupted. Rerun to continue.")
            return 130
        except Exception:
            LOG.exception("Collector stopped. Rerun to continue.")
            return 1
        finally:
            export_manifest(connection, root)
            counts = dict(connection.execute("SELECT status, COUNT(*) FROM objects GROUP BY status"))
            LOG.info("Saved state: %s | %s", root, counts)
            connection.close()


if __name__ == "__main__":
    raise SystemExit(main())
