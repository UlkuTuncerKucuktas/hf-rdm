import os
import time

import pytest
from datasets import Dataset, load_dataset
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import BadRequestError
from transformers import AutoTokenizer

from hf_rdm.invenio import SITES, TOKENS, drafts, loaded

SITES["sandbox"] = "https://sandbox.zenodo.org"
pytestmark = pytest.mark.skipif("https://sandbox.zenodo.org" not in TOKENS, reason="no token for Zenodo Sandbox")


@pytest.fixture
def name():
    name = f"sandbox/hf-rdm-test-{time.time_ns()}"
    yield name
    HfApi().delete_repo(name)


def test_a_folder_into_a_new_draft(name, tmp_path):
    folder = tmp_path / "folder"
    (folder / "onnx").mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    (folder / "onnx" / "model.bin").write_bytes(os.urandom(1_000_000))
    (folder / "empty.txt").touch()
    api = HfApi()
    repo = api.create_repo(name).repo_id
    api.upload_folder(repo_id=repo, folder_path=folder)
    assert sorted(api.list_repo_files(repo)) == ["config.json", "empty.txt", "onnx/model.bin"]
    path = hf_hub_download(repo, "onnx/model.bin", cache_dir=tmp_path)
    assert open(path, "rb").read() == (folder / "onnx" / "model.bin").read_bytes()


def test_a_file_replaced_and_a_file_deleted(name, tmp_path):
    api = HfApi()
    api.create_repo(name)
    api.upload_file(path_or_fileobj=b"first", path_in_repo="a.txt", repo_id=name)
    api.upload_file(path_or_fileobj=b"more", path_in_repo="b.txt", repo_id=name)
    api.upload_file(path_or_fileobj=b"second", path_in_repo="a.txt", repo_id=name)
    api.delete_file("b.txt", repo_id=name)
    assert api.list_repo_files(name) == ["a.txt"]
    assert open(hf_hub_download(name, "a.txt", cache_dir=tmp_path), "rb").read() == b"second"


def test_copies_of_one_file(name, tmp_path):
    same = os.urandom(200_000)
    for n in range(3):
        (tmp_path / f"checkpoint-{n}").mkdir()
        (tmp_path / f"checkpoint-{n}" / "tokenizer.bin").write_bytes(same)
    api = HfApi()
    api.create_repo(name)
    api.upload_folder(repo_id=name, folder_path=tmp_path)
    assert len(api.list_repo_files(name)) == 3


def test_the_title_in_a_new_process(name):
    api = HfApi()
    api.create_repo(name)
    api.upload_file(path_or_fileobj=b"first", path_in_repo="a.txt", repo_id=name)
    # The search of the site learns of a new draft only after a second or two.
    time.sleep(4)
    drafts.clear()
    loaded.clear()
    assert api.list_repo_files(name) == ["a.txt"]


def test_what_a_draft_refuses(name):
    api = HfApi()
    with pytest.raises(BadRequestError):
        api.create_repo(name, private=True)
    api.create_repo(name)
    with pytest.raises(BadRequestError):
        api.upload_file(path_or_fileobj=b"first", path_in_repo="a.txt", repo_id=name, create_pr=True)
    assert api.list_repo_files(name) == []


def test_a_tokenizer_with_push_to_hub(name, tmp_path):
    tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-bert")
    repo = tokenizer.push_to_hub(name).repo_url.repo_id
    again = AutoTokenizer.from_pretrained(repo, cache_dir=tmp_path)
    assert again("Merhaba Aperta")["input_ids"] == tokenizer("Merhaba Aperta")["input_ids"]


def test_a_dataset_with_push_to_hub(name, tmp_path):
    repo = Dataset.from_dict({"text": ["a", "b", "c"]}).push_to_hub(name).repo_url.repo_id
    assert load_dataset(repo, split="train", cache_dir=str(tmp_path))["text"] == ["a", "b", "c"]
