import re
import time
from datetime import datetime

from harmony import Client

from plume import config, io_tropomi

RAW = config.REPO_ROOT / "data" / "raw" / "tropomi"
AT_ONCE = 8
WAITING = ("accepted", "previewing", "running", "running_with_errors")
FINISHED = ("successful", "complete_with_errors")


def orbits(text):
    return set(re.findall(r"_(\d{5})_\d{2}_\d{6}_", text))


def failed_images(client, folder):
    job_id = (folder / "job.txt").read_text().strip()
    errors = str(client.status(job_id).get("errors", []))
    days = re.findall(r"NO2____(\d{8})T", errors)
    return orbits(errors), min(days, default=None)


def box_of(plant):
    for site in config.load_sites():
        if config.slug(site["name"]) == plant:
            return io_tropomi.box_around(site["lat"], site["lon"])


def ask_again(client, folder, first_day):
    retry = folder / "retry.txt"
    if retry.exists():
        return
    year, month = folder.name.split("-")
    request = io_tropomi.month_request(box_of(folder.parent.name), int(year), int(month))
    request.temporal["start"] = datetime.strptime(first_day, "%Y%m%d")
    retry.write_text(client.submit(request))


def wait_for(client, job_id):
    status = client.status(job_id)["status"]
    while status in WAITING:
        time.sleep(60)
        status = client.status(job_id)["status"]
    return status


def collect(client, folder, failed):
    name = f"{folder.parent.name} {folder.name}"
    retry = folder / "retry.txt"
    job_id = retry.read_text()

    status = wait_for(client, job_id)
    if status not in FINISHED:
        retry.unlink()
        print(f"{name}: NASA says {status}, run me again")
        return

    downloads = []
    for url in client.result_urls(job_id):
        if orbits(url) & failed:
            downloads.append(client.download(url, str(folder), overwrite=True))
    for download in downloads:
        download.result()
    print(f"{name}: got {len(downloads)} of {len(failed)}")

    if len(downloads) < len(failed):
        retry.unlink()
    else:
        (folder / "retry_done.txt").write_text(job_id)


def main():
    username = config.get_secret("EARTHDATA_USERNAME")
    password = config.get_secret("EARTHDATA_PASSWORD")
    client = Client(auth=(username, password))

    months = []
    for folder in sorted(RAW.glob("*/2021-*")):
        if folder.parent.name == "obiliq" or (folder / "retry_done.txt").exists():
            continue
        failed, first_day = failed_images(client, folder)
        if failed:
            months.append((folder, failed, first_day))
    print(f"{len(months)} months with failed images")

    for start in range(0, len(months), AT_ONCE):
        group = months[start : start + AT_ONCE]
        for folder, failed, first_day in group:
            ask_again(client, folder, first_day)
        print(f"asked for {len(group)} months, waiting for NASA")
        for folder, failed, first_day in group:
            collect(client, folder, failed)


if __name__ == "__main__":
    main()
