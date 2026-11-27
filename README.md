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

A repo name is `aperta/<record id>` or `zenodo/<record id>`. The id of one version stays on that version. The id that all versions of a record share gives the newest one. Another InvenioRDM repository is one more line in `SITES` in `hf_rdm/invenio.py`.

It only reads for now. While the switch is on, the libraries reach these repositories and not huggingface.co.

The tests read from Aperta and Zenodo: `pip install pytest transformers datasets`, then `HF_RDM=1 pytest`.
