import base64
import hashlib
import os
import tempfile

from huggingface_hub import constants

from . import invenio as repository

# The client sends the bytes of a file under their hash and names the path only in the commit.
# A repository cannot rename a file, so the bytes wait here until then.
STAGED = os.path.join(constants.HF_HOME, "hf-rdm")


def places(objects):
    found = []
    for wanted in objects:
        place = {"oid": wanted["oid"], "size": wanted["size"]}
        # Without an address the client takes the bytes as sent already, which they are after a commit that failed.
        if not os.path.exists(os.path.join(STAGED, wanted["oid"])):
            place["actions"] = {"upload": {"href": f"https://hf-rdm.invalid/staged/{wanted['oid']}"}}
        found.append(place)
    return {"transfer": "basic", "objects": found}


def stage(oid, stream):
    os.makedirs(STAGED, exist_ok=True)
    # Copies of one file come from several threads at once, so each of them writes a file of its own first.
    with tempfile.NamedTemporaryFile(dir=STAGED, delete=False) as part:
        for chunk in stream:
            part.write(chunk)
    os.replace(part.name, os.path.join(STAGED, oid))


def commit(record, lines):
    files = {}
    for line in lines:
        kind, value = line["key"], line["value"]
        if kind == "lfsFile":
            files[value["path"]] = value["oid"]
        # An empty file comes inside the commit, so it joins the waiting ones here.
        if kind == "file":
            content = base64.b64decode(value["content"])
            files[value["path"]] = hashlib.sha256(content).hexdigest()
            stage(files[value["path"]], [content])
        if kind == "deletedFile":
            repository.remove(record, value["path"])
        if kind == "deletedFolder":
            for path in record["files"]:
                if path.startswith(value["path"].rstrip("/") + "/"):
                    repository.remove(record, path)
    if files:
        repository.start(record, list(files))
    for path, oid in files.items():
        with open(os.path.join(STAGED, oid), "rb") as content:
            repository.send(record, path, content)
    for oid in set(files.values()):
        os.remove(os.path.join(STAGED, oid))
