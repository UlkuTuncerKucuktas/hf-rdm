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

A repo name is `aperta/<record id>`, `zenodo/<record id>`, or a DOI of theirs such as `10.48623/aperta.304004`. The id or DOI of one version stays on that version. The one that all versions of a record share gives the newest. Another InvenioRDM repository is its short name and its DOI prefix in `SITES` in `hf_rdm/invenio.py`.

Every other name goes to huggingface.co as before, so one script can load a base model from the Hub and a record from Aperta. While the switch is on, files from the Hub come as plain downloads, without Xet.

It only reads for now.

The tests read from Aperta, Zenodo and the Hub: `pip install pytest transformers datasets`, then `HF_RDM=1 pytest`.
