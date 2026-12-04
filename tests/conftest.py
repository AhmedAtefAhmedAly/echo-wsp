import os
import shutil

import numpy as np
import pytest

from wsp.paths import ROOT, SANDBOX_IMAGE, WEIGHTS_NPZ


def pytest_configure(config):
    # Never /tmp: test files go under the project tree.
    if not config.option.basetemp:
        config.option.basetemp = str(ROOT / ".tmp_work" / "pytest")
    os.makedirs(os.path.dirname(os.path.abspath(config.option.basetemp)), exist_ok=True)


def pytest_collection_modifyitems(config, items):
    if shutil.which("apptainer") and shutil.which("mksquashfs") and SANDBOX_IMAGE.exists():
        return
    skip = pytest.mark.skip(reason="needs apptainer, mksquashfs and container/sandbox.sif")
    for item in items:
        if "sandbox" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def tiny_export(tmp_path):
    """An export folder with two small tensors."""
    d = tmp_path / "export"
    d.mkdir()
    np.savez(d / WEIGHTS_NPZ, T0=np.eye(3, dtype=np.float32), T1=np.arange(4, dtype=np.float32))
    return d
