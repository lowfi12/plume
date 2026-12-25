"""Utiliziing NASA's Harmony API, we download TROPOMI NO2 data for Obiliq and the US sites"""

import argparse
import time
from datetime import datetime

from harmony import Client

from plume import config, io_tropomi

RAW = config.REPO_ROOT / "data" / "raw" / "tropomi"
LOG = RAW / "download_log.txt"


def slug(name):
    return name.lower().replace(".", "").replace(" ", "_")


def places(us_year):
    """(folder name, lat, lon, first day, last day), this is for every box or site"""
    sites = config.load_sites()
    plants = [s for s in sites if s["role"] == "target"]
    lat = sum(s["lat"] for s in plants) / len(plants)
    lon = sum(s["lon"] for s in plants) / len(plants)
    found = [("obiliq", lat, lon, io_tropomi.FIRST_DAY, datetime.now())]
    for s in sites:
        if s["role"] in ("train", "cluster"):
            first, last = datetime(us_year, 1, 1), datetime(us_year, 12, 31)
            found.append((slug(s["name"]), s["lat"], s["lon"], first, last))
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--us-year", type=int, default=2021)
    parser.add_argument("--test", action="store_true", help="Obiliq, July 2021 only")
    parser.add_argument("--obiliq-only", action="store_true", help="skip the US plants")
    args = parser.parse_args()

    client = Client(
        auth=(config.get_secret("EARTHDATA_USERNAME"), config.get_secret("EARTHDATA_PASSWORD"))
    )

    pending = []
    for name, lat, lon, first, last in places(args.us_year):
        if (args.test or args.obiliq_only) and name != "obiliq":
            continue
        months = [(2021, 7)] if args.test else io_tropomi.months_between(first, last)
        box = io_tropomi.box_around(lat, lon)
        for year, month in months:
            if len(pending) >= 40:
                break
            folder = RAW / name / f"{year}-{month:02d}"
            if (folder / "done.txt").exists():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            job_file = folder / "job.txt"
            if job_file.exists():
                job_id = job_file.read_text().strip()
                if not job_id:
                    print(f"{name} {year}-{month:02d}: job file is empty, skipping")
                    continue
            else:
                try:
                    job_id = client.submit(io_tropomi.month_request(box, year, month))
                except Exception as error:
                    if "No matching granules" in str(error):
                        print(f"{name} {year}-{month:02d}: no data at NASA yet, skipping")
                        continue
                    raise
                job_file.write_text(job_id)
            pending.append((name, year, month, folder, job_id))
    print(f"{len(pending)} months waiting at NASA")

    while pending:
        still_waiting = []
        for name, year, month, folder, job_id in pending:
            status = client.status(job_id)["status"]
            if status in ("failed", "canceled"):
                (folder / "job.txt").unlink(missing_ok=True)
                print(f"{name} {year}-{month:02d} {status} at NASA, will resubmit next run")
                continue
            if status not in ("successful", "complete_with_errors"):
                still_waiting.append((name, year, month, folder, job_id))
                continue
            files = [f.result() for f in client.download_all(job_id, directory=str(folder))]
            (folder / "done.txt").write_text(f"{job_id}\n{len(files)} files\n{status}\n")
            stamp = datetime.now().isoformat(timespec="seconds")
            with open(LOG, "a") as log:
                log.write(f"{stamp}  {name} {year}-{month:02d}  {len(files)} files\n")
            print(f"{name:<16} {year}-{month:02d}  {len(files)} files, {status}")
        pending = still_waiting
        if pending:
            print(f"{len(pending)} months still being cut at NASA, checking again in 5 minutes")
            time.sleep(300)


if __name__ == "__main__":
    main()
