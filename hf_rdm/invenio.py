import os
import time

from huggingface_hub import get_session

SITES = {
    "aperta": "https://aperta.ulakbim.gov.tr",
    "10.48623": "https://aperta.ulakbim.gov.tr",
    "zenodo": "https://zenodo.org",
    "10.5281": "https://zenodo.org",
}
for added in os.environ.get("HF_RDM_SITES", "").split():
    first, site = added.split("=")
    SITES[first] = site.rstrip("/")
loaded = {}


def owns(repo):
    return repo.split("/")[0] in SITES


def load(repo):
    # The repositories allow 133 calls a minute, so an answer is kept for ten seconds.
    if repo in loaded and time.monotonic() - loaded[repo][0] < 10:
        return loaded[repo][1]
    session = get_session()
    first, id = repo.split("/")
    site = SITES[first]
    if first.startswith("10."):
        # <site>/doi/<doi> leads to the page of the record, <site>/records/<id>.
        page = session.head(f"{site}/doi/{repo}", timeout=10)
        page.raise_for_status()
        id = page.url.path.split("/")[-1]
    answer = session.get(
        f"{site}/api/records/{id}", headers={"Accept": "application/vnd.inveniordm.v1+json"}, timeout=10
    )
    answer.raise_for_status()
    found = answer.json()
    files = {}
    # A record with restricted files lists none.
    for key, file in found["files"].get("entries", {}).items():
        files[key] = {
            "size": file["size"],
            "md5": file["checksum"].removeprefix("md5:"),
            "content": file["links"]["content"],
        }
    record = {"id": found["links"]["self"], "restricted": found["access"]["files"] == "restricted", "files": files}
    loaded[repo] = time.monotonic(), record
    return record


def content(file, range):
    session = get_session()
    headers = {"Range": range} if range else {}
    request = session.build_request("GET", file["content"], headers=headers, timeout=10)
    return session.send(request, stream=True, follow_redirects=False)
