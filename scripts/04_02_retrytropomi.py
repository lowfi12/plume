import re
import sys
import time
from datetime import datetime

from harmony import Client

from plume import config, io_tropomi

RAW = config.REPO_ROOT / "data" / "raw" / "tropomi"
TEST_MONTH = RAW / "coyote" / "2021-06"
AT_ONCE = 8
WAITING = {"accepted", "previewing", "running", "running_with_errors"}


def slug(name):
    """The folder name of a plant: Milton R. Young -> milton_r_young."""
    return re.sub(r"\W+", "_", name.lower())


PLACES = {slug(site["name"]): (site["lat"], site["lon"]) for site in config.load_sites()}


def orbits(text):
    """Every orbit number in a text of file names."""
    return set(re.findall(r"_(\d{5})_\d{2}_\d{6}_", text))


def failed_images(client, folder):
    """The orbits that failed at NASA for this month, and the first day it happened."""
    job_id = re.search(r"[0-9a-f-]{36}", (folder / "job.txt").read_text())[0]
    errors = str(client.status(job_id).get("errors", []))
    days = re.findall(r"NO2____(\d{8})T", errors)
    return orbits(errors), min(days, default=None)


def ask_again(client, folder, first_day):
    """The same request as before, but starting on the first failed day."""
    year, month = map(int, folder.name.split("-"))
    box = io_tropomi.box_around(*PLACES[folder.parent.name])
    request = io_tropomi.month_request(box, year, month)
    request.temporal["start"] = datetime.strptime(first_day, "%Y%m%d")
    job_id = client.submit(request)
    (folder / "retry.txt").write_text(job_id)
    return job_id


def collect(client, folder, job_id, failed):
    """Download only the images that failed the first time."""
    urls = [url for url in client.result_urls(job_id) if orbits(url) & failed]
    for download in [client.download(url, str(folder), overwrite=True) for url in urls]:
        download.result()
    (folder / "retry_done.txt").write_text(job_id)
    return len(urls)


def main():
    client = Client(
        auth=(config.get_secret("EARTHDATA_USERNAME"), config.get_secret("EARTHDATA_PASSWORD"))
    )
    folders = [TEST_MONTH] if "--test" in sys.argv else sorted(RAW.glob("*/2021-*"))
    to_do = [
        folder
        for folder in folders
        if folder.parent.name != "obiliq" and not (folder / "retry_done.txt").exists()
    ]
    running = {}
    while to_do or running:
        while to_do and len(running) < AT_ONCE:
            folder = to_do.pop(0)
            failed, first_day = failed_images(client, folder)
            if not failed:
                continue
            retry = folder / "retry.txt"
            job_id = retry.read_text() if retry.exists() else ask_again(client, folder, first_day)
            running[folder] = (job_id, failed)
            print(f"{folder.parent.name} {folder.name}: asked for {len(failed)} images")
        for folder, (job_id, failed) in list(running.items()):
            status = client.status(job_id)["status"]
            if status in WAITING:
                continue
            del running[folder]
            if status in {"successful", "complete_with_errors"}:
                got = collect(client, folder, job_id, failed)
                print(f"{folder.parent.name} {folder.name}: got {got} of {len(failed)}")
            else:
                (folder / "retry.txt").unlink()
                print(f"{folder.parent.name} {folder.name}: NASA says {status}, run me again")
        if running:
            print(f"{len(running)} months at NASA, {len(to_do)} still to ask for")
            time.sleep(120)
    print("done")


if __name__ == "__main__":
    main()
