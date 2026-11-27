# hf-rdm

Keep models and datasets in an InvenioRDM repository, such as Aperta or Zenodo, and push, pull and publish them with the unchanged Hugging Face libraries.

## 1. Install

```bash
pip install git+https://github.com/UlkuTuncerKucuktas/hf-rdm
export HF_RDM=1
```

`HF_RDM=1` switches it on. In a notebook, `hf_rdm.on()` in the first cell does the same, before a Hugging Face library is imported.

## 2. Add your key

Make a token in your account at the repository, at `<its address>/account/settings/applications/tokens/new/`, and give it next to the repository's address. It goes nowhere else. Pulling a published record needs no key.

```bash
export HF_RDM_TOKENS="https://aperta.ulakbim.gov.tr=<your token>"
```

## 3. Add a repository

Aperta and Zenodo are known as `aperta` and `zenodo`. Any other InvenioRDM repository gets a short name you choose, and its DOI prefix if you want to name its records by DOI:

```bash
export HF_RDM_SITES="tuwien=https://researchdata.tuwien.ac.at 10.48436=https://researchdata.tuwien.ac.at"
```

## 4. Push a model

```python
model.push_to_hub("aperta/my-bert")
tokenizer.push_to_hub("aperta/my-bert")
```

This fills a draft titled `my-bert`, a new one or your draft with that title, and prints its id, such as `aperta/304123`. Nobody else sees a draft. `Dataset.push_to_hub`, `upload_folder` and `hf upload` work the same way. A later push replaces a file, and `delete_repo` discards the draft. The files wait in the folder `hf-rdm` of the Hugging Face cache until they are sent, so a push needs that much free disk.

## 5. Pull a model

```python
model = AutoModel.from_pretrained("aperta/my-bert")
```

With your key this reads your draft, by its title or by its id. Once it is published, anyone reads it by its id or its DOI, without a key:

```python
AutoModel.from_pretrained("aperta/304123")
AutoTokenizer.from_pretrained("10.48623/aperta.304123")
load_dataset("aperta/303981", data_files="STI_Knowledge_Attitudes_Medical_Students_Data.csv")
```

`hf download aperta/304005 --repo-type dataset` works too. Every name that is not a repository's goes to huggingface.co as before.

## 6. Publish

Publishing cannot be taken back, so it is a call of its own. It returns the DOI.

```python
import hf_rdm

hf_rdm.publish(
    "aperta/my-bert",
    creators=["Yılmaz, Ayşe"],
    license="cc-by-4.0",
    publisher="Aperta",
    fields={"custom_fields.aperta:science_branches": [{"id": "sub_991"}]},
)
```

A creator written as `Family, Given` is a person, any other name is an organisation. Every other field has the name the repository itself uses, and a name that is not a Python word goes in `fields`. When a field is missing, the repository says which, and nothing is published. `hf_rdm.choices("aperta", "aperta:science_branches", "dil")` lists the ids such a field allows.

## What was tried

Pulling from Aperta, Zenodo and TU Wien. Pushing into drafts on Aperta and on Zenodo Sandbox, Zenodo's site for tests. Publishing on both: the ten records of [aperta-model-repository](https://github.com/UlkuTuncerKucuktas/aperta-model-repository) were filled and published on Aperta with it. A published record takes no more files, and a new version of one is not built yet.

The tests read from Aperta, Zenodo, TU Wien and the Hub: `pip install pytest transformers datasets`, then `HF_RDM=1 pytest`. With a Zenodo Sandbox token in `HF_RDM_TOKENS` they also fill drafts there and discard them.
