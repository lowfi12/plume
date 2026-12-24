from harmony import Client

from plume.config import REPO_ROOT, get_secret

client = Client(auth=(get_secret("EARTHDATA_USERNAME"), get_secret("EARTHDATA_PASSWORD")))

for job_file in (REPO_ROOT / "data" / "raw" / "tropomi").glob("*/*/job.txt"):
    site = job_file.parts[-3]
    if site == "obiliq" or (job_file.parent / "done.txt").exists():
        continue
    client.cancel(job_file.read_text().strip())
    (job_file.parent / "cancelled.txt").write_text("cancelled")
    job_file.unlink()
    print("cancelled", site, job_file.parent.name)
