import os
import time
from datetime import date
from urllib.parse import quote

import httpx2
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
TOKENS = {}
for added in os.environ.get("HF_RDM_TOKENS", "").split():
    site, token = added.split("=", 1)
    TOKENS[site.rstrip("/")] = token
loaded = {}
drafts = {}


def owns(repo):
    return repo.split("/")[0] in SITES


def authorization(url):
    # A token goes only to the address it was given for.
    for site, token in TOKENS.items():
        if url.startswith(site + "/"):
            return {"Authorization": f"Bearer {token}"}
    return {}


def ask(method, url, timeout=10, **more):
    headers = {"Accept": "application/vnd.inveniordm.v1+json"} | authorization(url)
    if "content" in more:
        headers["Content-Type"] = "application/octet-stream"
    answer = get_session().request(method, url, headers=headers, timeout=timeout, **more)
    if answer.status_code == 429:
        # A site allows so many calls a minute, and says in how many seconds the next one is free.
        time.sleep(int(answer.headers["Retry-After"]) + 1)
        if "content" in more:
            more["content"].seek(0)
        answer = get_session().request(method, url, headers=headers, timeout=timeout, **more)
    answer.raise_for_status()
    return answer


def load(repo):
    # A site allows so many calls a minute, so an answer is kept for ten seconds.
    if repo in loaded and time.monotonic() - loaded[repo][0] < 10:
        return loaded[repo][1]
    first, id = repo.split("/")
    site = SITES[first]
    if first.startswith("10."):
        # <site>/doi/<doi> leads to the page of the record, <site>/records/<id>.
        page = get_session().head(f"{site}/doi/{repo}", timeout=10)
        page.raise_for_status()
        id = page.url.path.split("/")[-1]
    try:
        found = ask("GET", f"{site}/api/records/{drafts.get(repo, id)}").json()
    except httpx2.HTTPStatusError as error:
        if error.response.status_code != 404 or site not in TOKENS:
            raise
        # What is not published answers only as a draft, and only to its owner.
        found = ask("GET", f"{site}/api/records/{mine(site, repo, id)}/draft").json()
        # The search learns of a new draft only after a second or two, so this one is remembered.
        drafts[repo] = found["id"]
    # The address is put together here and not taken from the answer, so that a token stays on its own site.
    url = f"{site}/api/records/{found['id']}" + ("" if found["is_published"] else "/draft")
    files = {}
    # A record with restricted files lists none, and a file whose upload did not finish has no checksum.
    for key, file in found["files"].get("entries", {}).items():
        if "checksum" in file:
            files[key] = {
                "size": file["size"],
                "md5": file["checksum"].removeprefix("md5:"),
                "content": f"{url}/files/{quote(key)}/content",
            }
    record = {
        "name": f"{first}/{found['id']}",
        "url": url,
        "draft": not found["is_published"],
        "restricted": found["access"]["files"] == "restricted",
        "files": files,
    }
    loaded[repo] = time.monotonic(), record
    return record


def mine(site, repo, name):
    # A name that is not the id of a draft is the title of one of the owner's drafts.
    if repo in drafts:
        return drafts[repo]
    found = ask("GET", f"{site}/api/user/records", params={"q": f'metadata.title:"{name}"'}).json()
    for hit in found["hits"]["hits"]:
        if hit["metadata"]["title"] == name and not hit["is_published"]:
            return hit["id"]
    return name


def content(file, range):
    session = get_session()
    headers = authorization(file["content"]) | ({"Range": range} if range else {})
    request = session.build_request("GET", file["content"], headers=headers, timeout=10)
    return session.send(request, stream=True, follow_redirects=False)


def draft(repo, kind):
    first, name = repo.split("/")
    site = SITES[first]
    if site not in TOKENS:
        raise PermissionError(f"HF_RDM_TOKENS has no token for {site}")
    try:
        load(repo)
    except httpx2.HTTPStatusError as error:
        if error.response.status_code != 404:
            raise
        # A name that stands for nothing yet is the title of a new draft.
        metadata = {"title": name, "resource_type": {"id": kind}, "publication_date": date.today().isoformat()}
        drafts[repo] = ask("POST", f"{site}/api/records", json={"metadata": metadata}).json()["id"]
    return drafts.get(repo, name)


def start(record, paths):
    files = f"{record['url']}/files"
    # A name cannot be written twice, so what a replaced file or a failed upload left there goes first.
    for entry in ask("GET", files).json()["entries"]:
        if entry["key"] in paths:
            ask("DELETE", f"{files}/{quote(entry['key'])}")
    ask("POST", files, json=[{"key": path} for path in paths])


def send(record, path, content):
    file = f"{record['url']}/files/{quote(path)}"
    ask("PUT", f"{file}/content", timeout=None, content=content)
    ask("POST", f"{file}/commit")


def remove(record, path):
    ask("DELETE", f"{record['url']}/files/{quote(path)}")


def discard(repo):
    ask("DELETE", load(repo)["url"])
    # The draft is forgotten under each of its names.
    gone = drafts[repo]
    for name in [name for name, id in drafts.items() if id == gone]:
        del drafts[name]
    loaded.clear()


def choices(first, name, text=""):
    # A list has the name of its field, with or without the section in front.
    url = f"{SITES[first]}/api/vocabularies/{name.rpartition('.')[2]}"
    found = ask("GET", url, params={"q": text, "size": 25}).json()
    return {hit["id"]: hit["title_l10n"] for hit in found["hits"]["hits"]}


def publish(repo, creators, license=None, fields=None, **more):
    record = load(repo)
    if not record["draft"]:
        raise ValueError(f"{repo} is published already")
    found = ask("GET", record["url"]).json()
    people = []
    for name in creators:
        # "Family, Given" is a person, any other name an organisation.
        if ", " in name:
            family, given = name.split(", ", 1)
            who = {"type": "personal", "family_name": family, "given_name": given}
        else:
            who = {"type": "organizational", "name": name}
        people.append({"person_or_org": who})
    found["metadata"]["creators"] = people
    if license:
        found["metadata"]["rights"] = [{"id": license}]
    # Every other field has the name the site gives it: "section.name", or plainly the name of a metadata field.
    for name, value in ((fields or {}) | more).items():
        section, _, key = name.rpartition(".")
        found[section or "metadata"][key] = value
    try:
        saved = ask("PUT", record["url"], json=found).json()
    except httpx2.HTTPStatusError as error:
        if error.response.status_code != 400:
            raise
        # A value the site does not know is refused at once, with a message that says which.
        raise ValueError(f"{repo} was not saved. {error.response.json()['message']}") from None
    if saved.get("errors"):
        missing = [f"{error['field']}: {' '.join(error['messages'])}" for error in saved["errors"]]
        raise ValueError(f"{repo} cannot be published yet. {'; '.join(missing)}")
    published = ask("POST", f"{record['url']}/actions/publish", timeout=60).json()
    loaded.clear()
    # A site that gives no DOI still gives the record its id.
    doi = published["pids"].get("doi")
    return doi["identifier"] if doi else published["id"]
