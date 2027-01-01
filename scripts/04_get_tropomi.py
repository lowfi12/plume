"""Utiliziing NASA's Harmony API, we download TROPOMI NO2 data for Obiliq and the US sites"""

import argparse
import time
from datetime import datetime

from harmony import Client

from plume import config, io_tropomi

RAW = config.REPO_ROOT / "data" / "raw" / "tropomi"
LOG = RAW / "download_log.txt"
AT_ONCE = 40


def places(args):
    """(folder name, lat, lon, first day, last day), this is for every box or site"""
    sites = config.load_sites()
    plants = [s for s in sites if s["role"] == "target"]
    lat = sum(s["lat"] for s in plants) / len(plants)
    lon = sum(s["lon"] for s in plants) / len(plants)
    if args.test:
        july = datetime(2021, 7, 1)
        return [("obiliq", lat, lon, july, july)]

    found = [("obiliq", lat, lon, io_tropomi.FIRST_DAY, datetime.now())]
    if not args.obiliq_only:
        first, last = datetime(args.us_year, 1, 1), datetime(args.us_year, 12, 31)
        for s in sites:
            if s["role"] in ("train", "cluster"):
                found.append((config.slug(s["name"]), s["lat"], s["lon"], first, last))
    return found


def missing_months(args):
    for name, lat, lon, first, last in places(args):
        box = io_tropomi.box_around(lat, lon)
        for year, month in io_tropomi.months_between(first, last):
            folder = RAW / name / f"{year}-{month:02d}"
            if not (folder / "done.txt").exists():
                yield folder, io_tropomi.month_request(box, year, month)


def ask_nasa(client, folder, request):
    job_file = folder / "job.txt"
    if job_file.exists():
        job_id = job_file.read_text().strip()
        if not job_id:
            print(f"{folder.parent.name} {folder.name}: job file is empty, skipping")
        return job_id

    try:
        job_id = client.submit(request)
    except Exception as error:
        if "No matching granules" not in str(error):
            raise
        print(f"{folder.parent.name} {folder.name}: no data at NASA yet, skipping")
        return None
    folder.mkdir(parents=True, exist_ok=True)
    job_file.write_text(job_id)
    return job_id


def collect(client, folder, job_id):
    """False while NASA is still working on it"""
    name = folder.parent.name
    status = client.status(job_id)["status"]
    if status in ("failed", "canceled"):
        (folder / "job.txt").unlink()
        print(f"{name} {folder.name} {status} at NASA, will resubmit next run")
        return True
    if status not in ("successful", "complete_with_errors"):
        return False

    files = [f.result() for f in client.download_all(job_id, directory=str(folder))]
    (folder / "done.txt").write_text(f"{job_id}\n{len(files)} files\n{status}\n")
    with open(LOG, "a") as log:
        stamp = datetime.now().isoformat(timespec="seconds")
        log.write(f"{stamp}  {name} {folder.name}  {len(files)} files\n")
    print(f"{name:<16} {folder.name}  {len(files)} files, {status}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--us-year", type=int, default=2021)
    parser.add_argument("--test", action="store_true", help="Obiliq, July 2021 only")
    parser.add_argument("--obiliq-only", action="store_true", help="skip the US plants")
    args = parser.parse_args()

    client = Client(
        auth=(config.get_secret("EARTHDATA_USERNAME"), config.get_secret("EARTHDATA_PASSWORD"))
    )

    waiting = []
    for folder, request in missing_months(args):
        job_id = ask_nasa(client, folder, request)
        if job_id:
            waiting.append((folder, job_id))
        if len(waiting) == AT_ONCE:
            break
    print(f"{len(waiting)} months waiting at NASA")

    while waiting:
        waiting = [month for month in waiting if not collect(client, *month)]
        if waiting:
            print(f"{len(waiting)} months still being cut at NASA, checking again in 5 minutes")
            time.sleep(300)


if __name__ == "__main__":
    main()
