import hashlib
import json
import re
from urllib.parse import parse_qs

import httpx2
from huggingface_hub import get_session

from . import invenio as repository
from . import upload

REPO = r"[^/]+/[^/]+"
API = rf"/api/(?:models|datasets)/{REPO}"
INFO = rf"{API}(?:/revision/(?P<revision>[^/]+))?"
TREE = rf"{API}/tree/(?P<revision>[^/]+)/?(?P<folder>.*)"
PATHS = rf"{API}/paths-info/(?P<revision>[^/]+)"
FILE = rf"/(?:datasets/)?{REPO}/resolve/(?P<revision>[^/]+)/(?P<path>.+)"
PREUPLOAD = rf"{API}/preupload/(?P<revision>[^/]+)"
BATCH = rf"/(?:datasets/)?{REPO}\.git/info/lfs/objects/batch"
COMMIT = rf"{API}/commit/(?P<revision>[^/]+)"
issued = {}


class Refused(Exception):
    def __init__(self, status, code, message):
        # The message is in the body only, because a header cannot carry every letter.
        self.response = httpx2.Response(status, headers={"X-Error-Code": code}, json={"error": message})


def answer(request):
    method, path = request.method, request.url.path
    if method == "PUT" and path.startswith("/staged/"):
        upload.stage(path.removeprefix("/staged/"), request.stream)
        return httpx2.Response(200)
    # The call does not say which repo the card belongs to, so no card goes to the Hub.
    if path == "/api/validate-yaml":
        return httpx2.Response(200, json={"errors": [], "warnings": []})
    repo = named(request)
    if repo is None or not repository.owns(repo):
        return to_the_hub(request)
    try:
        if method == "GET" and (found := re.fullmatch(INFO, path)):
            record = record_at(repo, found["revision"] or "main")
            return httpx2.Response(200, json=info(repo, record))
        if method == "GET" and (found := re.fullmatch(TREE, path)):
            record = record_at(repo, found["revision"])
            recursive = request.url.params.get("recursive") == "true"
            return httpx2.Response(200, json=tree(repo, record, found["folder"], recursive))
        if method == "POST" and (found := re.fullmatch(PATHS, path)):
            record = record_at(repo, found["revision"])
            paths = parse_qs(request.read().decode()).get("paths", [])
            return httpx2.Response(200, json=paths_info(record, paths))
        if found := re.fullmatch(FILE, path):
            record = record_at(repo, found["revision"])
            if method == "HEAD" or found["path"] not in record["files"]:
                return head(record, found["path"])
            if method == "GET":
                return repository.content(record["files"][found["path"]], request.headers.get("Range"))
        if path == "/api/repos/create":
            asked = json.loads(request.read())
            if asked.get("visibility", "public") != "public":
                raise Refused(400, "", f"{repo} cannot be private: only its owner sees a draft, and everyone a record")
            kind = asked.get("type", "model")
            id = repository.draft(repo, kind)
            # The libraries go on with the id in this address, whatever name they came with.
            return httpx2.Response(200, json={"url": address(kind, f"{repo.split('/')[0]}/{id}")})
        if path == "/api/repos/delete":
            draft_at(repo, "main")
            repository.discard(repo)
            return httpx2.Response(200)
        if "create_pr" in request.url.params:
            raise Refused(400, "", "a repository has no pull requests")
        if method == "POST" and (found := re.fullmatch(PREUPLOAD, path)):
            draft_at(repo, found["revision"])
            files = json.loads(request.read())["files"]
            modes = [{"path": file["path"], "uploadMode": "lfs", "shouldIgnore": False} for file in files]
            return httpx2.Response(200, json={"files": modes})
        if method == "POST" and re.fullmatch(BATCH, path):
            return httpx2.Response(200, json=upload.places(json.loads(request.read())["objects"]))
        if method == "POST" and (found := re.fullmatch(COMMIT, path)):
            return committed(request, repo, found["revision"])
    except Refused as refused:
        return refused.response
    except httpx2.HTTPStatusError as error:
        status = error.response.status_code
        code = {403: "GatedRepo", 404: "RepoNotFound"}.get(status, "")
        # A site says in a message of its own why it refused.
        said = error.response.json()["message"] if "json" in error.response.headers.get("Content-Type", "") else ""
        return Refused(status, code, f"{error.request.url} answered {status}. {said}").response
    return Refused(405, "", f"hf-rdm has no answer to {method} {path}").response


def to_the_hub(request):
    session = get_session()
    host = request.url.host.replace("hf-rdm.invalid", "huggingface.co")
    # The Host header would still name the made-up address.
    headers = [(name, value) for name, value in request.headers.raw if name.lower() != b"host"]
    forwarded = session.build_request(
        request.method,
        request.url.copy_with(host=host),
        headers=headers,
        content=request.read(),
        extensions=request.extensions,
    )
    return session.send(forwarded, stream=True, follow_redirects=False)


def named(request):
    # datasets asks the dataset viewer about a repo in the query.
    if "dataset" in request.url.params:
        return request.url.params["dataset"]
    # create_repo, delete_repo and move_repo name the repo in the body.
    if request.url.path in ("/api/repos/create", "/api/repos/delete"):
        body = json.loads(request.read())
        return f"{body['organization']}/{body['name']}"
    if request.url.path == "/api/repos/move":
        return json.loads(request.read())["fromRepo"]
    found = re.match(rf"/(?:api/)?(?:(?:models|datasets|spaces|kernels)/)?({REPO})", request.url.path)
    if found:
        return found[1].removesuffix(".git")


def record_at(repo, revision):
    # A hash we gave out keeps meaning the same files, also after the record got a new version.
    if (repo, revision) in issued:
        return issued[repo, revision]
    record = repository.load(repo)
    if record["restricted"]:
        raise Refused(403, "GatedRepo", f"the files of {repo} are restricted")
    listing = sorted((path, file["md5"]) for path, file in record["files"].items())
    # A draft and the record it becomes have the same hash while their files are the same.
    place = record["url"].removesuffix("/draft")
    record["sha"] = hashlib.sha1(json.dumps([place, listing]).encode()).hexdigest()
    # A draft can still change, so its hash is good only while it fits.
    if not record["draft"]:
        issued[repo, record["sha"]] = record
    if revision not in ("main", record["sha"]):
        raise Refused(404, "RevisionNotFound", f"{repo} has no revision {revision}, each version has its own id")
    return record


def draft_at(repo, revision):
    record = record_at(repo, revision)
    if not record["draft"]:
        raise Refused(403, "", f"{repo} is published and cannot be changed")
    return record


def address(kind, name):
    folder = "datasets/" if kind == "dataset" else ""
    return f"https://hf-rdm.invalid/{folder}{name}"


def committed(request, repo, revision):
    record = draft_at(repo, revision)
    try:
        upload.commit(record, [json.loads(line) for line in request.read().splitlines()])
    finally:
        # The next question about the draft gets its new file list, under each of its names.
        repository.loaded.clear()
    record = record_at(repo, "main")
    kind = "dataset" if request.url.path.startswith("/api/datasets/") else "model"
    return httpx2.Response(
        200,
        headers={"X-HF-Warning": f"{record['name']}; {record['name']} is a draft and not published yet"},
        json={"commitUrl": f"{address(kind, record['name'])}/commit/{record['sha']}", "commitOid": record["sha"]},
    )


def info(repo, record):
    siblings = []
    for path, file in record["files"].items():
        siblings.append({"rfilename": path, "size": file["size"]})
    return {"id": repo, "sha": record["sha"], "siblings": siblings}


def tree(repo, record, folder, recursive):
    inside = folder + "/" if folder else ""
    entries = []
    for path, file in record["files"].items():
        if path.startswith(inside):
            entries.append(entry(path, file))
    if folder and not entries:
        raise Refused(404, "EntryNotFound", f"{repo} has no folder {folder}")
    for path in folders(record["files"]):
        if path.startswith(inside):
            entries.append({"type": "directory", "path": path, "oid": record["sha"]})
    if not recursive:
        entries = [e for e in entries if "/" not in e["path"].removeprefix(inside)]
    return sorted(entries, key=lambda e: e["path"])


def paths_info(record, paths):
    files = record["files"]
    found = [entry(path, files[path]) for path in paths if path in files]
    for path in folders(files):
        if path in paths:
            found.append({"type": "directory", "path": path, "oid": record["sha"]})
    return found


def head(record, path):
    commit = {"X-Repo-Commit": record["sha"]}
    if path not in record["files"]:
        return httpx2.Response(404, headers=commit | {"X-Error-Code": "EntryNotFound"})
    file = record["files"][path]
    return httpx2.Response(200, headers=commit | {"ETag": f'"{file["md5"]}"', "Content-Length": str(file["size"])})


def entry(path, file):
    return {"type": "file", "path": path, "size": file["size"], "oid": file["md5"]}


def folders(files):
    found = set()
    for path in files:
        parts = path.split("/")
        for n in range(1, len(parts)):
            found.add("/".join(parts[:n]))
    return found
