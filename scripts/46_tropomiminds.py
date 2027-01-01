from importlib import import_module
from itertools import product

from harmony import Client, Collection

from plume import config, io_tropomi

us = import_module("13_split_us")

COLLECTION = "C2263977000-GES_DISC"
RAW = config.REPO_ROOT / "data" / "raw" / "minds"
PLANTS = ["new_madrid", "thomas_hill", "craig", "jim_bridger"]
MONTHS = [3, 7, 10]


def ask_nasa(client, plant, month):
    site = us.SITES[plant]
    box = io_tropomi.box_around(site["lat"], site["lon"])
    request = io_tropomi.month_request(box, 2021, month)
    request.collection = Collection(id=COLLECTION)
    return client.submit(request)


def download(client, folder):
    job_id = (folder / "job.txt").read_text()
    client.wait_for_processing(job_id, show_progress=True)
    files = [f.result() for f in client.download_all(job_id, directory=str(folder))]
    status = client.status(job_id)["status"]
    (folder / "done.txt").write_text(f"{job_id}\n{len(files)} files\n{status}\n")
    print(f"{folder.parent.name} {folder.name}: {len(files)} files, {status}")


def main():
    client = Client(
        auth=(config.get_secret("EARTHDATA_USERNAME"), config.get_secret("EARTHDATA_PASSWORD"))
    )

    folders = []
    for plant, month in product(PLANTS, MONTHS):
        folder = RAW / plant / f"2021-{month:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "job.txt").exists():
            (folder / "job.txt").write_text(ask_nasa(client, plant, month))
        folders.append(folder)

    for folder in folders:
        if not (folder / "done.txt").exists():
            download(client, folder)


if __name__ == "__main__":
    main()
