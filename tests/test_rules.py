import json
import pathlib
import subprocess
import sys

import pytest

from leakaudit.cli import main
from leakaudit.env_rules import check_environment
from leakaudit.rules import analyse_source
from leakaudit.scanner import scan

FIX = pathlib.Path(__file__).parent / "fixtures"


def rules_for(path):
    return {f.rule for f in scan(FIX / path)}


def test_transformer_fitted_before_split():
    assert "LK001" in rules_for("leaky_pipeline.py")


def test_feature_selection_before_split():
    assert "LK002" in rules_for("leaky_pipeline.py")


def test_unseeded_split_flagged():
    assert "LK005" in rules_for("leaky_pipeline.py")


def test_group_column_with_random_split():
    assert "LK004" in rules_for("leaky_pipeline.py")


def test_pipeline_and_group_cv_are_clean():
    """A correct script must produce no findings - no false positives."""
    assert rules_for("clean_pipeline.py") == set()


def test_resampling_before_split():
    assert "LK003" in rules_for("resample_first.py")


def test_eval_set_on_test_split():
    assert "LK006" in rules_for("eval_set_holdout.py")


def test_notebook_execution_order_and_install_pin():
    found = rules_for("out_of_order.ipynb")
    assert "LK020" in found       # 7 then 3
    assert "LK021" in found       # one cell never run
    assert "LK022" in found       # !pip install without ==


def test_notebook_cells_do_not_emit_parse_noise():
    """Magics and partial cells must not produce LK000 for every cell."""
    assert "LK000" not in rules_for("out_of_order.ipynb")


def test_severity_grades_follow_the_measured_inflation():
    """LK002 (+0.093 AUC) outranks LK001 (+0.004, n.s.) - see README."""
    by_rule = {f.rule: f.severity for f in scan(FIX / "leaky_pipeline.py")}
    assert by_rule["LK002"] == "high"
    assert by_rule["LK001"] == "medium"
    assert by_rule["LK004"] == "high"


def test_unparseable_file_does_not_crash(tmp_path):
    bad = tmp_path / "broken.py"
    bad.write_text("def f(:\n")
    out = analyse_source(bad.read_text(), "broken.py")
    assert out and out[0].rule == "LK000"


def test_unpinned_requirements(tmp_path):
    (tmp_path / "requirements.txt").write_text(
        "# comment\nnumpy\npandas==2.1.0\nscikit-learn>=1.3\n")
    rules = {f.rule for f in check_environment(tmp_path)}
    assert "LK030" in rules


def test_pinned_requirements_pass(tmp_path):
    (tmp_path / "requirements.txt").write_text("numpy==1.26.4\npandas==2.1.0\n")
    (tmp_path / ".python-version").write_text("3.11.9\n")
    rules = {f.rule for f in check_environment(tmp_path)}
    assert "LK030" not in rules and "LK032" not in rules


def test_missing_environment_description(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    rules = {f.rule for f in check_environment(tmp_path)}
    assert "LK031" in rules and "LK032" in rules


def test_severity_sorting():
    findings = scan(FIX / "leaky_pipeline.py")
    order = [f.severity for f in findings]
    assert order == sorted(order, key=lambda s: {"high": 0, "medium": 1, "low": 2}[s])


def test_cli_exit_code_and_ignore(capsys):
    assert main([str(FIX / "leaky_pipeline.py")]) == 1
    assert main([str(FIX / "clean_pipeline.py")]) == 0
    assert main([str(FIX / "leaky_pipeline.py"), "--fail-on", "never"]) == 0


def test_cli_json_output(tmp_path, capsys):
    out = tmp_path / "r.json"
    main([str(FIX / "leaky_pipeline.py"), "-f", "json", "-o", str(out)])
    data = json.loads(out.read_text())
    assert data["summary"]["total"] == len(data["findings"]) > 0


def test_cli_markdown_output(capsys):
    main([str(FIX / "leaky_pipeline.py"), "-f", "markdown"])
    text = capsys.readouterr().out
    assert text.startswith("# Reproducibility audit") and "| Severity |" in text


def test_cli_missing_target():
    assert main(["definitely/not/here"]) == 2


def test_module_entry_point():
    r = subprocess.run([sys.executable, "-m", "leakaudit", str(FIX / "clean_pipeline.py")],
                       capture_output=True, text=True)
    assert r.returncode == 0
