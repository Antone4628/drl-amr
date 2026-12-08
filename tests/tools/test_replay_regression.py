"""The replay regression's driver (tools/jexpresso/replay/replay_regression.py):
its pure functions, its plan of legs and its refusals. No Julia runs here; the
instrument itself is run by hand (bridge roadmap B1.4, recipes section 8.24).

Run: pytest tests/tools/test_replay_regression.py -v
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

DRIVER = Path(__file__).resolve().parents[2] / "tools/jexpresso/replay/replay_regression.py"


@pytest.fixture(scope="module")
def driver():
    spec = importlib.util.spec_from_file_location("replay_regression", DRIVER)
    module = importlib.util.module_from_spec(spec)
    # The driver defines a dataclass, which looks its module up by name.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _tree(root: Path, files: dict[str, bytes]) -> Path:
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


def test_manifest_lists_every_file_with_its_digest(driver, tmp_path):
    root = _tree(tmp_path / "a", {"x.txt": b"one", "iter_1/iter_1_1.vtu": b"two"})
    found = driver.manifest(root)
    assert found == {
        "x.txt": hashlib.sha256(b"one").hexdigest(),
        "iter_1/iter_1_1.vtu": hashlib.sha256(b"two").hexdigest(),
    }


def test_manifest_skips_a_named_directory(driver, tmp_path):
    root = _tree(tmp_path / "a", {"x.txt": b"one", ".jexpresso_cache/c.jld2": b"cache"})
    assert set(driver.manifest(root, skip=(".jexpresso_cache",))) == {"x.txt"}
    assert set(driver.manifest(root)) == {"x.txt", ".jexpresso_cache/c.jld2"}


def test_read_manifest_takes_shasum_lines(driver, tmp_path):
    path = tmp_path / "m.sha256"
    path.write_text("aa  ./iter_1/iter_1_1.vtu\nbb  ./simulation.pvd\n\ncc  plain.txt\n")
    assert driver.read_manifest(path) == {"iter_1/iter_1_1.vtu": "aa", "simulation.pvd": "bb", "plain.txt": "cc"}


def test_a_written_manifest_reads_back(driver, tmp_path):
    root = _tree(tmp_path / "a", {"x.txt": b"one", "d/y.txt": b"two"})
    found = driver.manifest(root)
    path = tmp_path / "m.sha256"
    path.write_text("".join(f"{digest}  ./{name}\n" for name, digest in sorted(found.items())))
    assert driver.read_manifest(path) == found


def test_compare_is_empty_on_equal_manifests(driver):
    assert driver.compare({"a": "1", "b": "2"}, {"b": "2", "a": "1"}) == []


def test_compare_names_each_kind_of_difference(driver):
    found = driver.compare({"a": "1", "b": "2", "c": "3"}, {"b": "9", "c": "3", "d": "4"})
    assert found == ["only_first a", "differs b", "only_second d"]


def test_frame_files_takes_one_frame_only(driver):
    names = ["iter_1.pvtu", "iter_1/iter_1_1.vtu", "iter_10.pvtu", "iter_10/iter_10.p4est", "simulation.pvd"]
    assert driver.frame_files(names, 1) == ["iter_1.pvtu", "iter_1/iter_1_1.vtu"]
    assert driver.frame_files(names, 10) == ["iter_10.pvtu", "iter_10/iter_10.p4est"]
    assert driver.frame_files(names, 2) == []


BASE = {
    "PATH": "/usr/bin",
    "INSOLVE_TEND": "1.0",
    "INSOLVE_DT_OUT": "5",
    "REPLAY_MODE": "stale",
    "PYTHON_JULIACALL_HANDLE_SIGNALS": "yes",
    "JULIA_LOAD_PATH": "stale",
    "JEXPRESSO_GLUE_UNVERIFIED": "1",
    "OPENBLAS_NUM_THREADS": "12",
}
PATHS = (Path("/j/julia"), Path("/p/Jexpresso"), Path("/d/side"), Path("/d/backends/jexpresso"))


@pytest.mark.parametrize("kind", ["native", "julia_glue", "python_glue"])
def test_child_env_drops_run_lengths_and_sets_one_blas_thread(driver, kind):
    env = driver.child_env(dict(BASE), kind, *PATHS)
    for name in driver.DROPPED:
        assert name not in env
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    assert env["PATH"] == "/usr/bin"


def test_child_env_native_has_no_load_path_and_no_override(driver):
    env = driver.child_env(dict(BASE), "native", *PATHS)
    assert "JULIA_LOAD_PATH" not in env
    assert "JEXPRESSO_GLUE_UNVERIFIED" not in env


def test_child_env_glue_legs_carry_the_load_path_and_the_override(driver):
    for kind in ("julia_glue", "python_glue"):
        env = driver.child_env(dict(BASE), kind, *PATHS)
        assert env["JULIA_LOAD_PATH"] == "@:/d/side:/d/backends/jexpresso:@stdlib"
        assert env["JEXPRESSO_GLUE_UNVERIFIED"] == "1"


def test_child_env_python_leg_has_the_six_variables(driver):
    env = driver.child_env(dict(BASE), "python_glue", *PATHS)
    assert env["PYTHON_JULIACALL_EXE"] == "/j/julia"
    assert env["PYTHON_JULIACALL_PROJECT"] == "/p/Jexpresso"
    assert env["JULIA_CONDAPKG_BACKEND"] == "Null"
    assert env["PYTHON_JULIACALL_STARTUP_FILE"] == "no"
    assert env["PYTHON_JULIACALL_THREADS"] == "1"


def test_child_env_refuses_an_unknown_kind(driver):
    with pytest.raises(ValueError):
        driver.child_env(dict(BASE), "other", *PATHS)


def test_child_env_does_not_change_its_argument(driver):
    base = dict(BASE)
    driver.child_env(base, "python_glue", *PATHS)
    assert base == BASE


def test_fields_selects_lines_by_their_first_parts(driver):
    text = "noise\ncheck\tG1\tOK\tx\nrecord\tverified\ttrue\ncheck\tG1\tFAIL\ty\n"
    assert driver.fields(text, "check") == [["check", "G1", "OK", "x"], ["check", "G1", "FAIL", "y"]]
    assert driver.fields(text, "record", "verified") == [["record", "verified", "true"]]


def test_plan_orders_the_legs_and_sets_the_one_flag_length(driver):
    legs = driver.plan(
        ["one_flag", "native", "glue_python", "glue_julia"],
        Path("/j/julia"), Path("/c/python"), Path("/p/Jexpresso"), Path("/d/case"), Path("/d/replay"),
    )
    assert [leg.name for leg in legs] == list(driver.ALL_LEGS)
    by_name = {leg.name: leg for leg in legs}
    assert by_name["one_flag"].extra["INSOLVE_TEND"] == "2.0"
    assert by_name["one_flag"].extra["REPLAY_MODE"] == "one_flag"
    assert by_name["glue_julia"].extra["REPLAY_MODE"] == "replay"
    assert "INSOLVE_TEND" not in by_name["glue_julia"].extra
    assert by_name["native"].argv[-2:] == [driver.EQUATIONS, driver.CASE]
    assert by_name["glue_python"].argv[0] == "/c/python"
    assert driver.TREE in by_name["glue_python"].argv and driver.BLOB in by_name["glue_python"].argv


def test_plan_takes_a_subset(driver):
    legs = driver.plan(["native"], Path("/j"), Path("/c"), Path("/p"), Path("/d"), Path("/r"))
    assert [leg.name for leg in legs] == ["native"]


def test_main_refuses_an_output_directory_that_exists(driver, tmp_path, capsys):
    assert driver.main(["--out", str(tmp_path)]) == 2
    assert "refused\tout_exists" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_main_refuses_an_unknown_leg(driver, tmp_path, capsys):
    out = tmp_path / "new"
    assert driver.main(["--out", str(out), "--legs", "native,other"]) == 2
    assert "refused\tunknown_legs\tother" in capsys.readouterr().out
    assert not out.exists()


def test_main_stops_at_the_preconditions_before_any_process(driver, tmp_path, capsys):
    out = tmp_path / "new"
    absent, no_julia = str(tmp_path / "absent"), str(tmp_path / "nojulia")
    code = driver.main(["--out", str(out), "--jexpresso", absent, "--julia", no_julia])
    text = capsys.readouterr().out
    assert code == 1
    assert "check\tP1\tFAIL\texists\tjexpresso" in text
    assert "result\treplay\tFAIL" in text
    assert not out.exists()
