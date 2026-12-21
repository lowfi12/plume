from datetime import datetime
from pathlib import Path

import netCDF4
from harmony import BBox, Client, Collection, Request

from plume.config import REPO_ROOT, get_secret

COLLECTION = "C2089270961-GES_DISC"  # TROPOMI Version 2
OUT = REPO_ROOT / "data" / "raw" / "tropomi_look"

client = Client(auth=(get_secret("EARTHDATA_USERNAME"), get_secret("EARTHDATA_PASSWORD")))

request = Request(
    collection=Collection(id=COLLECTION),
    spatial=BBox(20.09, 41.96, 22.05, 43.41),  # west, south, east, north
    temporal={"start": datetime(2021, 7, 1), "stop": datetime(2021, 7, 2)},
)
job_id = client.submit(request)
print("job submitted:", job_id)
client.wait_for_processing(job_id, show_progress=True)

OUT.mkdir(parents=True, exist_ok=True)
files = [f.result() for f in client.download_all(job_id, directory=str(OUT), overwrite=True)]
for path in files:
    print(path, round(Path(path).stat().st_size / 1e6, 2), "MB")


def walk(group, indent=""):
    for name, var in group.variables.items():
        print(f"{indent}{name}  {var.dimensions}  {var.shape}")
    for name, sub in group.groups.items():
        print(f"{indent}[{name}]")
        walk(sub, indent + "    ")


with netCDF4.Dataset(files[0]) as ds:
    walk(ds)
