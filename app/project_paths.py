"""Runtime assets can live next to this checkout or in an existing workspace."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("FAST_PERCEPTION_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()


def online_adapter_path():
    unified = ROOT / "variants/unified/native_online_adapter/libfast_perception_online.so"
    if unified.is_file():
        return unified
    return ROOT / "native_online_adapter/libfast_perception_online.so"
