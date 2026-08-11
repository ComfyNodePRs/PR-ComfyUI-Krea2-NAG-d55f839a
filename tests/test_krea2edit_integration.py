import pathlib
import sys
import types


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from krea2edit_integration import resolve_krea2edit_helpers


def _compatible_module(name):
    module = types.ModuleType(name)
    for helper_name in (
        "_fit_encode_image",
        "_fit_src",
        "_imgids",
        "_imgids_offset",
        "_ref_attn_bias",
        "_to_4d",
        "krea2_edit_forward",
    ):
        setattr(module, helper_name, lambda: None)
    return module


def test_resolves_registry_module_without_assuming_directory_case():
    module_name = "custom_nodes.comfyui-krea2edit"
    module = _compatible_module(module_name)
    node_class = type("Krea2EditModelPatch", (), {"__module__": module_name})
    sys.modules[module_name] = module
    try:
        resolved = resolve_krea2edit_helpers({"Krea2EditModelPatch": node_class})
    finally:
        del sys.modules[module_name]

    assert resolved is module


def test_rejects_an_incompatible_krea2edit_api():
    module_name = "custom_nodes.renamed-krea2edit"
    module = types.ModuleType(module_name)
    node_class = type("Krea2EditModelPatch", (), {"__module__": module_name})
    sys.modules[module_name] = module
    try:
        try:
            resolve_krea2edit_helpers({"Krea2EditModelPatch": node_class})
        except RuntimeError as error:
            assert "update it to v1.2.5 or newer" in str(error)
            assert "Missing API" in str(error)
        else:
            raise AssertionError("an incompatible Krea2Edit module was accepted")
    finally:
        del sys.modules[module_name]
