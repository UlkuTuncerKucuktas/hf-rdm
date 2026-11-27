import hashlib
import json
import re
from urllib.parse import parse_qs

import httpx2
from huggingface_hub import get_session

from . import invenio as repository

REPO = r"[^/]+/[^/]+"
API = rf"/api/(?:models|datasets)/{REPO}"
INFO = rf"{API}(?:/revision/(?P<revision>[^/]+))?"
TREE = rf"{API}/tree/(?P<revision>[^/]+)/?(?P<folder>.*)"
PATHS = rf"{API}/paths-info/(?P<revision>[^/]+)"
FILE = rf"/(?:datasets/)?{REPO}/resolve/(?P<revision>[^/]+)/(?P<path>.+)"
issued = {}


class Refused(Exception):
    def __init__(self, status, code, message):
        # The message is in the body only, because a header cannot carry every letter.
        self.response = httpx2.Response(status, headers={"X-Error-Code": code}, json={"error": message})


def answer(request):
    repo = named(request)
    if repo is None or not repository.owns(repo):
        return to_the_hub(request)
    method, path = request.method, request.url.path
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
    except Refused as refused:
        return refused.response
    except httpx2.HTTPStatusError as error:
        status = error.response.status_code
        code = {403: "GatedRepo", 404: "RepoNotFound"}.get(status, "")
        return Refused(status, code, f"{error.request.url} answered {status}").response
    return Refused(405, "", f"hf-rdm only reads, it has no answer to {method} {path}").response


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
    found = re.match(rf"/(?:api/)?(?:(?:models|datasets|spaces|kernels)/)?({REPO})", request.url.path)
    if found:
        return found[1]


def record_at(repo, revision):
    # A hash we gave out keeps meaning the same files, also after the record got a new version.
    if (repo, revision) in issued:
        return issued[repo, revision]
    record = repository.load(repo)
    if record["restricted"]:
        raise Refused(403, "GatedRepo", f"the files of {repo} are restricted")
    listing = sorted((path, file["md5"]) for path, file in record["files"].items())
    record["sha"] = hashlib.sha1(json.dumps([record["id"], listing]).encode()).hexdigest()
    issued[repo, record["sha"]] = record
    if revision not in ("main", record["sha"]):
        raise Refused(404, "RevisionNotFound", f"{repo} has no revision {revision}, each version has its own id")
    return record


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
