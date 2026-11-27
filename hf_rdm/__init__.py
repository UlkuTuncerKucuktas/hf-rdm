import os
import sys

from . import switch

# The startup file loads this package in every Python process, so the Hub library is loaded only inside a call.


def on():
    # For a notebook, where HF_RDM cannot be set before Python starts. A cell that runs again changes nothing.
    if os.environ.get("HF_ENDPOINT") == "https://hf-rdm.invalid":
        return
    if "huggingface_hub" in sys.modules:
        raise RuntimeError("hf_rdm.on() has to come before the first import of a Hugging Face library")
    os.environ["HF_RDM"] = "1"
    switch.on()


def publish(repo, creators, license=None, fields=None, **more):
    from . import invenio

    return invenio.publish(repo, creators, license, fields, **more)


def choices(first, name, text=""):
    from . import invenio

    return invenio.choices(first, name, text)
