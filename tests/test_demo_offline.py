"""The README points newcomers at ``examples/demo_offline.py``; keep it runnable."""

from __future__ import annotations

import importlib.util
import tempfile

from tests.conftest import REPO_ROOT


def test_offline_demo_runs_end_to_end(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(REPO_ROOT)  # the demo spec uses repo-relative schema/eval paths
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    spec = importlib.util.spec_from_file_location(
        "demo_offline", REPO_ROOT / "examples" / "demo_offline.py"
    )
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)

    demo.main()

    out = capsys.readouterr().out
    assert "ranked source(s)" in out
    assert out.count("exit_reason       : completed") == 2  # Engine A and Engine B
    assert "sample record:" in out
