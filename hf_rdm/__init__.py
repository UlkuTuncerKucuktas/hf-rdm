# The startup file loads this package in every Python process, so the Hub library is loaded only inside a call.


def publish(repo, creators, license=None, fields=None, **more):
    from . import invenio

    return invenio.publish(repo, creators, license, fields, **more)


def choices(first, name, text=""):
    from . import invenio

    return invenio.choices(first, name, text)
