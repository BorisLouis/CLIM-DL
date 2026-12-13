from clim_dl.runs import find_run, model_group, new_run_dir


def _mk(p):
    p.mkdir(parents=True)
    (p / "config.yaml").write_text("x")
    return p


def test_run_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIM_DATA_DIR", str(tmp_path))
    r = tmp_path / "runs"
    old = _mk(r / "model_A" / "2026-11-17_a_4h")
    assert find_run("a_4h") == old
    assert find_run("model_A/2026-11-17_a_4h") == old
    assert find_run("b_4h") is None
    new = new_run_dir("a_4h", "model_A", "2026-11-17")
    assert new.name == "2026-11-17_a_4h_v2" and not new.exists()
    _mk(new)
    newer = _mk(r / "model_A" / "2026-12-13_a_4h")
    assert find_run("a_4h") == newer
    assert find_run("2026-11-17_a_4h_v2") == new
    assert find_run("a_4h_x") is None
    assert model_group({"model": {"heads": ["semantic", "embedding"]}}) == "model_B"
    assert model_group({"model": {"heads": ["semantic", "boundary"]}}) == "model_A"
