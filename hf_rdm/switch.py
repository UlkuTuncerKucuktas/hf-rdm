import importlib.util
import os
import sys


def on():
    # Python 3.12 reads a .pth file twice in a virtual environment.
    if os.environ.get("HF_RDM") != "1" or waiting in sys.meta_path:
        return
    # An address that exists only inside this process. A process without this package
    # that inherits it cannot resolve it, so a Hub token never goes anywhere.
    os.environ["HF_ENDPOINT"] = "https://hf-rdm.invalid"
    # Xet's own client would ask that address for its next token, in the middle of a long download.
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    sys.meta_path.insert(0, waiting)


class WhenTheHubLoads:
    # Mounting waits for the import of huggingface_hub, so a script can still set HF_HOME before it.
    def find_spec(self, name, path, target=None):
        if name != "huggingface_hub":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        load = spec.loader.exec_module

        def exec_module(module):
            load(module)
            mount()

        spec.loader.exec_module = exec_module
        return spec


waiting = WhenTheHubLoads()


def mount():
    import httpx2
    import huggingface_hub

    from . import hub

    class Adapter(httpx2.BaseTransport):
        def handle_request(self, request):
            return hub.answer(request)

    hooks = huggingface_hub.get_session().event_hooks
    huggingface_hub.set_client_factory(
        lambda: httpx2.Client(
            mounts={"all://*hf-rdm.invalid": Adapter()}, event_hooks=hooks, follow_redirects=True, timeout=None
        )
    )
