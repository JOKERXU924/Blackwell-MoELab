"""Default off. Only the explicit architecture alias opts into grouped GEMM."""
import os
from threading import RLock

ARCH = "EP12OlmoeForCausalLM"
TARGET = "moelab_ep.model:" + ARCH
_lock = RLock()
registrations = 0
attempts = 0

def register():
    global registrations, attempts
    if os.environ.get("P12_MODE", "off") not in ("owner","reuse","merged","native_qk"):
        return
    from importlib.metadata import version
    if version("vllm") != "0.11.0":
        raise RuntimeError("moelab-grouped requires vllm 0.11.0")
    from vllm import ModelRegistry
    with _lock:
        attempts += 1
        old = ModelRegistry.models.get(ARCH)
        if old is not None:
            if (getattr(old,"module_name",None),getattr(old,"class_name",None)) != tuple(TARGET.split(":")):
                raise RuntimeError("Architecture alias already owned by another plugin")
            return
        ModelRegistry.register_model(ARCH, TARGET)
        registrations += 1
