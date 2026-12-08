"""Galaxy XML macro expansion and restricted Cheetah template evaluation harness."""

from __future__ import annotations

import ast
import copy
import operator
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path

GALAXY_DIR = Path(__file__).resolve().parent.parent / "galaxy"
TOOL_SUBCOMMANDS: dict[str, str] = {
    "ccnv_extract.xml": "extract",
    "ccnv_ref_gc.xml": "ref-gc",
    "ccnv_reference.xml": "reference",
    "ccnv_ref_qc.xml": "ref-qc",
    "ccnv_predict.xml": "predict",
}

_CHEETAH_VAR_RE = re.compile(
    r"\$\{([^}]+)\}|\$([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)"
)
_CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.In: lambda a, b: operator.contains(b, a),
    ast.NotIn: lambda a, b: not operator.contains(b, a),
}


def load_macros() -> tuple[dict[str, str], dict[str, ET.Element]]:
    """Parse token definitions and XML macros from galaxy/macros.xml."""
    macros_root = ET.parse(GALAXY_DIR / "macros.xml").getroot()
    tokens: dict[str, str] = {}
    xml_macros: dict[str, ET.Element] = {}
    for child in macros_root:
        if child.tag == "token":
            name = child.attrib.get("name")
            if name:
                tokens[name] = child.text or ""
        elif child.tag == "xml":
            name = child.attrib.get("name")
            if name:
                xml_macros[name] = child
    return tokens, xml_macros


def expand_macros_in_tree(
    node: ET.Element, xml_macros: dict[str, ET.Element]
) -> list[str]:
    """Expand <expand macro='...'> elements in place and return referenced names."""
    seen: list[str] = []
    idx = 0
    children = list(node)
    while idx < len(children):
        child = children[idx]
        if child.tag == "expand":
            macro_name = child.attrib["macro"]
            seen.append(macro_name)
            if macro_name not in xml_macros:
                idx += 1
                continue
            replacement = [copy.deepcopy(el) for el in list(xml_macros[macro_name])]
            children[idx : idx + 1] = replacement
            node[:] = children
            continue
        seen.extend(expand_macros_in_tree(child, xml_macros))
        idx += 1
    return seen


def resolve_tokens(text: str, tokens: dict[str, str]) -> str:
    """Resolve @TOKEN@ placeholders iteratively using declared macro tokens."""
    resolved = text
    for _ in range(5):
        changed = False
        for token_name, token_val in tokens.items():
            if token_name in resolved:
                resolved = resolved.replace(token_name, token_val)
                changed = True
        if not changed:
            break
    return resolved


class AttrDict(dict[str, object]):
    """Dictionary exposing keys as attributes for Galaxy Cheetah evaluation."""

    def __getattr__(self, key: str) -> object:
        try:
            return self[key]
        except KeyError as err:
            raise AttributeError(key) from err


class GalaxyDataset:
    """Simulated Galaxy HistoryDatasetAssociation value inside Cheetah context."""

    def __init__(
        self,
        path: Path | str,
        fmt: str,
        *,
        bam_index: Path | str | None = None,
        cram_index: Path | str | None = None,
    ) -> None:
        self.path = str(path)
        self.fmt = fmt
        self.metadata = AttrDict(
            bam_index=str(bam_index) if bam_index is not None else None,
            cram_index=str(cram_index) if cram_index is not None else None,
        )

    def __str__(self) -> str:
        return self.path

    def __bool__(self) -> bool:
        return bool(self.path)

    def is_of_type(self, candidate: str) -> bool:
        return self.fmt == candidate


def _eval_ast(node: ast.AST, env: dict[str, object]) -> object:
    """Safely evaluate a restricted Python/Cheetah AST expression without eval/exec."""
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, env)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Attribute):
        return getattr(_eval_ast(node.value, env), node.attr)
    if isinstance(node, ast.Tuple):
        return tuple(_eval_ast(el, env) for el in node.elts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not bool(_eval_ast(node.operand, env))
    if isinstance(node, ast.BinOp):
        lhs, rhs = _eval_ast(node.left, env), _eval_ast(node.right, env)
        fn = operator.add if isinstance(node.op, ast.Add) else operator.sub
        return fn(lhs, rhs)
    if isinstance(node, ast.BoolOp):
        want_truthy = isinstance(node.op, ast.Or)
        val: object = not want_truthy
        for sub in node.values:
            val = _eval_ast(sub, env)
            if bool(val) is want_truthy:
                return val
        return val
    if isinstance(node, ast.IfExp):
        return _eval_ast(node.body if _eval_ast(node.test, env) else node.orelse, env)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        lhs = _eval_ast(node.left, env)
        rhs = _eval_ast(node.comparators[0], env)
        return _CMP_OPS[type(node.ops[0])](lhs, rhs)
    if isinstance(node, ast.Call):
        fn_obj = _eval_ast(node.func, env)
        if not callable(fn_obj):
            raise TypeError(f"Uncallable expression in Cheetah: {ast.dump(node)}")
        return fn_obj(*[_eval_ast(arg, env) for arg in node.args])
    raise ValueError(f"Unsupported Cheetah AST node: {ast.dump(node)}")


def _eval_cheetah_expr(raw_expr: str, env: dict[str, object]) -> object:
    py_expr = re.sub(r"\$([A-Za-z_]\w*)", r"\1", raw_expr)
    return _eval_ast(ast.parse(py_expr, mode="eval"), env)


def _render_cheetah_lines(
    lines: list[str], idx: int, env: dict[str, object], out: list[str], *, active: bool
) -> int:
    while idx < len(lines):
        raw_line = lines[idx]
        s = raw_line.strip()
        if s in {"#end if", "#end for", "#else:"} or s.startswith("#elif "):
            return idx
        if s.startswith("#if ") and s.endswith(":"):
            ok = active and bool(_eval_cheetah_expr(s[4:-1], env))
            taken = ok
            idx = _render_cheetah_lines(lines, idx + 1, env, out, active=ok)
            while idx < len(lines) and lines[idx].strip().startswith("#elif "):
                expr = lines[idx].strip()[6:-1]
                ok = active and (not taken) and bool(_eval_cheetah_expr(expr, env))
                taken = taken or ok
                idx = _render_cheetah_lines(lines, idx + 1, env, out, active=ok)
            if idx < len(lines) and lines[idx].strip() == "#else:":
                idx = _render_cheetah_lines(
                    lines, idx + 1, env, out, active=active and not taken
                )
            idx += 1
        elif s.startswith("#for ") and s.endswith(":"):
            lhs_str, rhs_str = s[5:-1].split(" in ", 1)
            names = [tok.strip().lstrip("$") for tok in lhs_str.split(",")]
            body = idx + 1
            raw_it = _eval_cheetah_expr(rhs_str, env) if active else ()
            items = list(raw_it) if isinstance(raw_it, Iterable) else []
            if active and items:
                for item in items:
                    vals = item if isinstance(item, tuple) else (item,)
                    env.update(zip(names, vals, strict=True))
                    idx = _render_cheetah_lines(lines, body, env, out, active=True)
            else:
                idx = _render_cheetah_lines(lines, body, env, out, active=False)
            idx += 1
        elif s.startswith("#set "):
            if active:
                k, v = s[5:].split("=", 1)
                env[k.strip().lstrip("$")] = _eval_cheetah_expr(v.strip(), env)
            idx += 1
        else:
            if active:
                esc = raw_line.replace(r"\$", "\x00")
                rendered = _CHEETAH_VAR_RE.sub(
                    lambda m: str(_eval_cheetah_expr(m.group(1) or m.group(2), env)),
                    esc,
                ).replace("\x00", "$")
                out.append(rendered)
            idx += 1
    return idx


def render_cheetah_command(
    xml_name: str, context: dict[str, object], *, xml_dir: Path = GALAXY_DIR
) -> str:
    """Expand XML macros/tokens and evaluate Cheetah directives in <command>."""
    tokens, xml_macros = load_macros()
    root = ET.parse(xml_dir / xml_name).getroot()
    expand_macros_in_tree(root, xml_macros)
    cmd_el = root.find("command")
    if cmd_el is None or cmd_el.text is None:
        raise AssertionError(f"Missing <command> in {xml_name}")
    template = resolve_tokens(cmd_el.text, tokens)
    env: dict[str, object] = {
        "bool": bool,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "str": str,
        **context,
    }
    out_lines: list[str] = []
    lines = template.splitlines()
    end_idx = _render_cheetah_lines(lines, 0, env, out_lines, active=True)
    if end_idx != len(lines):
        raise AssertionError(f"Unconsumed Cheetah lines in {xml_name}")
    return " ".join(line.strip() for line in out_lines).strip() + "\n"


def run_rendered_galaxy_command(
    script_body: str, work_dir: Path
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Syntax-check with `bash -n` and execute against a stub `ccnv` shell function."""
    bash_bin = shutil.which("bash")
    if bash_bin is None:
        raise RuntimeError("bash binary is required for Galaxy command execution tests")

    syntax_proc = subprocess.run(
        [bash_bin, "-n"],
        input=script_body,
        text=True,
        capture_output=True,
        check=False,
    )
    if syntax_proc.returncode != 0:
        return syntax_proc, []

    stub_header = """\
ccnv() {
    printf '%s\\n' "$@" > ccnv_argv.txt
    if [ "${1:-}" = "predict" ]; then
        printf '#contig\\tstart\\tend\\n' | gzip -c > out_pred_bins.bed.gz
        printf '#contig\\tstart\\tend\\n' | gzip -c > out_pred_segments.bed.gz
        printf '#contig\\tstart\\tend\\n' | gzip -c > out_pred_calls.bed.gz
    fi
}
"""
    exec_proc = subprocess.run(
        [bash_bin, "-c", stub_header + "\n" + script_body],
        cwd=work_dir,
        env={"PATH": "/usr/bin:/bin", "GALAXY_SLOTS": "4"},
        text=True,
        capture_output=True,
        check=False,
    )
    argv_file = work_dir / "ccnv_argv.txt"
    recorded = (
        argv_file.read_text(encoding="utf-8").splitlines()
        if argv_file.is_file()
        else []
    )
    return exec_proc, recorded
