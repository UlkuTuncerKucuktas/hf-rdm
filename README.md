# hf-rdm

Read records of InvenioRDM repositories, such as Aperta and Zenodo, and upload and publish there, with the unchanged Hugging Face libraries.

```bash
pip install .
export HF_RDM=1
```

In a notebook the variable cannot be set in time. There `hf_rdm.on()` goes in the first cell, before a Hugging Face library is imported.

```python
from datasets import load_dataset
from transformers import AutoTokenizer

AutoTokenizer.from_pretrained("zenodo/20337937")
load_dataset("aperta/303981", data_files="STI_Knowledge_Attitudes_Medical_Students_Data.csv")
```

`hf download aperta/304005 --repo-type dataset` works the same way.

A repo name is `aperta/<record id>`, `zenodo/<record id>`, or a DOI of theirs such as `10.48623/aperta.304004`. The id or DOI of one version stays on that version. The one that all versions of a record share gives the newest.

Another InvenioRDM repository is added without a change to the package. Say what its names start with, a short name you choose or its DOI prefix, and give its address:

```bash
export HF_RDM_SITES="tuwien=https://researchdata.tuwien.ac.at 10.48436=https://researchdata.tuwien.ac.at"
```

Then `tuwien/f8tjt-k8y11` and `10.48436/f8tjt-k8y11` are the same record. A running script adds one with `SITES["tuwien"] = "https://researchdata.tuwien.ac.at"`, after `from hf_rdm.invenio import SITES`.

Every other name goes to huggingface.co as before, so one script can load a base model from the Hub and a record from Aperta. While the switch is on, files from the Hub come as plain downloads, without Xet.

An upload goes into a draft. It needs a token of your account at the repository, given next to the repository's address. This example uses Zenodo Sandbox, Zenodo's site for tests. Upload was tried there and on Aperta:

```bash
export HF_RDM_SITES="sandbox=https://sandbox.zenodo.org"
export HF_RDM_TOKENS="https://sandbox.zenodo.org=<your token>"
```

```python
tokenizer.push_to_hub("sandbox/my-bert")
```

`my-bert` is the title of the draft. Your draft with that title is filled, or a new one is made, and the answer names it by its id, such as `sandbox/650413`. With the token, the draft is read under either name like any record. A later upload replaces a file, `delete_file` removes one, and `delete_repo` discards the draft. A draft cannot be private and has no pull requests. The token goes only to the address it stands next to.

A file waits in the folder `hf-rdm` of the Hugging Face cache until its commit, so an upload needs that much free disk. A commit is not all or nothing: if it stops half way, the draft keeps what arrived, and the same call again sends the files once more from that folder.

Publishing is a call of its own, because it cannot be taken back:

```python
import hf_rdm

hf_rdm.publish("sandbox/my-bert", creators=["Yılmaz, Ayşe"], license="cc-by-4.0", publisher="Zenodo")
```

It returns the DOI. A creator written as `Family, Given` is a person, any other name is an organisation. Every other field is given under the name the repository itself uses, and when one is missing the repository says which. A name that is not a Python word goes in `fields`. Aperta, for example, also asks for a science branch:

```python
hf_rdm.publish(
    "aperta/my-bert",
    creators=["Yılmaz, Ayşe"],
    publisher="Aperta",
    fields={"custom_fields.aperta:science_branches": [{"id": "sub_991"}]},
)
```

`hf_rdm.choices("aperta", "aperta:science_branches", "dil")` lists the ids such a field allows, with their titles. A published record takes no more files.

The tests read from Aperta, Zenodo, TU Wien and the Hub: `pip install pytest transformers datasets`, then `HF_RDM=1 pytest`. With a token for `https://sandbox.zenodo.org` in `HF_RDM_TOKENS`, they also fill drafts there and discard them.
