# hf-rdm

Read records of InvenioRDM repositories, such as Aperta and Zenodo, with the unchanged Hugging Face libraries.

```bash
pip install .
export HF_RDM=1
```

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

It only reads for now.

The tests read from Aperta, Zenodo, TU Wien and the Hub: `pip install pytest transformers datasets`, then `HF_RDM=1 pytest`.
