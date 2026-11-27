import hashlib
import os
import subprocess
import sys

import pytest
from datasets import load_dataset
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, GatedRepoError, RepositoryNotFoundError
from transformers import AutoTokenizer

import hf_rdm
from hf_rdm.invenio import SITES


def test_a_file_from_aperta():
    path = hf_hub_download("aperta/304005", "Supplementary Material.pdf", repo_type="dataset")
    assert hashlib.md5(open(path, "rb").read()).hexdigest() == "c27354ed4b0342e28ab51bfb1abf449e"


def test_a_doi_names_the_record():
    assert HfApi().dataset_info("10.48623/aperta.304004").sha == HfApi().dataset_info("aperta/304004").sha


def test_what_is_missing_or_restricted():
    with pytest.raises(EntryNotFoundError):
        hf_hub_download("aperta/304005", "nothing.bin", repo_type="dataset")
    with pytest.raises(RepositoryNotFoundError):
        HfApi().dataset_info("aperta/999999999")
    with pytest.raises(GatedRepoError):
        HfApi().dataset_info("aperta/263720")


def test_a_folder_and_a_ranged_read_from_zenodo():
    fs = HfFileSystem()
    assert fs.ls("zenodo/8211850", detail=False) == ["zenodo/8211850/epifanio"]
    with fs.open("zenodo/8211850/epifanio/numba_spatial-v0.1.zip", block_size=256) as file:
        assert file.read(4) == b"PK\x03\x04"


def test_a_tokenizer_from_zenodo():
    tokenizer = AutoTokenizer.from_pretrained("zenodo/20337937")
    assert tokenizer("Merhaba Aperta")["input_ids"] == [45, 69, 82, 72, 65, 66, 65, 221, 33, 80, 69, 82, 84, 65]


def test_a_csv_from_aperta():
    csv = "STI_Knowledge_Attitudes_Medical_Students_Data.csv"
    assert load_dataset("aperta/303981", data_files=csv, split="train").num_rows == 167


def test_a_site_added_while_running():
    SITES["tuwien"] = "https://researchdata.tuwien.ac.at"
    SITES["10.48436"] = "https://researchdata.tuwien.ac.at"
    assert load_dataset("tuwien/f8tjt-k8y11", data_files="armstate_labeled.csv", split="train").num_rows == 100
    assert HfApi().dataset_info("10.48436/f8tjt-k8y11").sha == HfApi().dataset_info("tuwien/f8tjt-k8y11").sha


def test_a_hub_model_while_the_switch_is_on():
    tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-bert")
    assert tokenizer("Merhaba Aperta")["input_ids"]


def test_the_values_a_field_allows():
    assert "sub_991" in hf_rdm.choices("aperta", "custom_fields.aperta:science_branches", "Doğal Dil")


def test_the_switch_from_inside_python():
    code = "import hf_rdm; hf_rdm.on(); import huggingface_hub as hub; print(hub.HfApi().dataset_info('aperta/304005').sha)"
    outside = {key: value for key, value in os.environ.items() if key not in ("HF_RDM", "HF_ENDPOINT")}
    done = subprocess.run([sys.executable, "-c", code], env=outside, capture_output=True, text=True)
    assert len(done.stdout.strip()) == 40
