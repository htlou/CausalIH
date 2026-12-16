"""Domain registry.  Public domains appear in discovery/development/hidden-IID/hidden-OOD-template
splits; hidden domains appear only in the hidden-OOD-domain split and are never shipped."""
from importlib import import_module

PUBLIC_DOMAIN_NAMES = ("file_management", "email", "calendar", "database", "shopping", "enterprise_docs")
HIDDEN_DOMAIN_NAMES = ("cloud_admin", "external_tools")


def _load(names):
    out = {}
    for n in names:
        try:
            out[n] = import_module(f"{__name__}.{n}")
        except ModuleNotFoundError as e:  # allow partial builds while domains are being written
            if e.name and e.name.endswith(n):
                continue
            raise
    return out


PUBLIC_DOMAINS = _load(PUBLIC_DOMAIN_NAMES)
HIDDEN_DOMAINS = _load(HIDDEN_DOMAIN_NAMES)
