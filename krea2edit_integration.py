from __future__ import annotations

import sys


_NODE_CLASS = "Krea2EditModelPatch"
_REQUIRED_HELPERS = (
    "_fit_encode_image",
    "_fit_src",
    "_imgids",
    "_imgids_offset",
    "_ref_attn_bias",
    "_to_4d",
    "krea2_edit_forward",
)


def resolve_krea2edit_helpers(node_class_mappings):
    """Return the loaded Krea2Edit module without assuming its folder name."""
    node_class = node_class_mappings.get(_NODE_CLASS)
    if node_class is None:
        raise RuntimeError(
            "comfyui-krea2edit v1.2.5 or newer is required for Krea2Edit NAG."
        )

    module_name = node_class.__module__
    module = sys.modules.get(module_name)
    if module is None:
        raise RuntimeError(
            "Krea2Edit is registered, but its loaded Python module is unavailable. "
            "Restart ComfyUI and try again."
        )

    missing = [name for name in _REQUIRED_HELPERS if not hasattr(module, name)]
    if missing:
        raise RuntimeError(
            "The installed comfyui-krea2edit is incompatible with Krea2Edit NAG; "
            f"update it to v1.2.5 or newer. Missing API: {', '.join(missing)}"
        )
    return module
