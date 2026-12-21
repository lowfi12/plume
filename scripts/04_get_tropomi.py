"""Utiliziing NASA's Harmony API, we download TROPOMI NO2 data for the US sites to train our model"""

import argparse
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
    args = parser.parse_args()

    client = Client(
        auth=(config.get_secret("EARTHDATA_USERNAME"), config.get_secret("EARTHDATA_PASSWORD"))
    )

    # this is essentially a pipelining thing, we should run downloads alongside one another
    pending = []
    for name, lat, lon, first, last in places(args.us_year):
        if args.test and name != "obiliq":
            continue
        months = [(2021, 7)] if args.test else io_tropomi.months_between(first, last)
        box = io_tropomi.box_around(lat, lon)
        for year, month in months:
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

    for name, year, month, folder, job_id in pending:
        try:
            client.wait_for_processing(job_id)
            files = [f.result() for f in client.download_all(job_id, directory=str(folder))]
        except Exception as error:  # noqa: BLE001  (harmony-py raises plain Exception)
            (folder / "job.txt").unlink(missing_ok=True)
            print(f"{name} {year}-{month:02d} failed, will resubmit next run: {error}")
            continue
        (folder / "done.txt").write_text(f"{job_id}\n{len(files)} files\n")
        stamp = datetime.now().isoformat(timespec="seconds")
        with open(LOG, "a") as log:
            log.write(f"{stamp}  {name} {year}-{month:02d}  {len(files)} files\n")
        print(f"{name:<16} {year}-{month:02d}  {len(files)} files")


if __name__ == "__main__":
    main()