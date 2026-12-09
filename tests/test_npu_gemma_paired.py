"""Check both Gemma replay CLIs without importing the accelerator runtime."""
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest


GEMMA = Path(__file__).resolve().parents[1] / "benchmarks/pi05_950/gemma_block"


@pytest.mark.parametrize("script", ["paired.py", "paired_builds.py"])
@pytest.mark.parametrize("horizon", [None, 10, 50, 11])
def test_replay_horizon_reaches_model(script, horizon, tmp_path, monkeypatch):
    argv = [script, "--checkpoint", ".", "--data", ".", "--out", str(tmp_path / "out")]
    if script == "paired_builds.py":
        argv.extend(["--old-library", "reference.so"])
    if horizon is not None:
        argv.extend(["--horizon", str(horizon)])

    class ModelRequested(Exception):
        pass

    def load_model(path, **options):
        assert options["action_horizon"] == (50 if horizon is None else horizon)
        assert options["num_steps"] == 10
        raise ModelRequested

    # Stop before reading the checkpoint or starting graph capture.
    modules = {
        "flash_rt": SimpleNamespace(load_model=load_model),
        "flash_rt.datasets.libero": SimpleNamespace(_decode_image=None),
        "flash_rt.npu.models.pi05": SimpleNamespace(fast=None),
        "torch": SimpleNamespace(set_num_threads=lambda n: None, manual_seed=lambda n: None),
        "numpy": SimpleNamespace(),
        "pyarrow": SimpleNamespace(parquet=None),
        "pyarrow.parquet": SimpleNamespace(),
    }
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "path", [str(GEMMA), *sys.path])
    with patch.dict(sys.modules, modules), patch.dict(os.environ):
        if horizon == 11:
            with pytest.raises(SystemExit) as error:
                runpy.run_path(str(GEMMA / script), run_name="__main__")
            assert error.value.code == 2
            assert not (tmp_path / "out").exists()
        else:
            with pytest.raises(ModelRequested):
                runpy.run_path(str(GEMMA / script), run_name="__main__")
