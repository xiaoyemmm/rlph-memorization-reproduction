import ast
from pathlib import Path


def _parser_default_for(script: str, argument: str):
    tree = ast.parse(Path(script).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute) or node.func.attr != "add_argument":
            continue
        names = [arg.value for arg in node.args if isinstance(arg, ast.Constant)]
        if argument not in names:
            continue
        for keyword in node.keywords:
            if keyword.arg == "default" and isinstance(keyword.value, ast.Constant):
                return keyword.value.value
    raise AssertionError(f"Default for {argument} not found in {script}")


def test_run_overnight_defaults_to_cpu_overnight_config():
    assert _parser_default_for("scripts/run_overnight.py", "--config") == "configs/cpu_overnight.yaml"
