"""Contract and end-to-end staging tests for the Galaxy tool suite under galaxy/."""

from __future__ import annotations

import ast
import copy
import gzip
import json
import operator
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pysam
import typer.core
import typer.main
import yaml
from helpers import write_synthetic_sample, write_test_bam

import ccnv
from ccnv.cli import app
from ccnv.io.samplesheet import load_samplesheet

_GALAXY_DIR = Path(__file__).resolve().parent.parent / "galaxy"
_TOOL_SUBCOMMANDS: dict[str, str] = {
    "ccnv_extract.xml": "extract",
    "ccnv_reference.xml": "reference",
    "ccnv_ref_qc.xml": "ref-qc",
    "ccnv_predict.xml": "predict",
}
_CONTIGS: tuple[tuple[str, int], ...] = (
    ("chr1", 4000),
    ("chr2", 4000),
    ("chrX", 2000),
    ("chrY", 2000),
)
_BIN_SIZE = 500


def _load_macros() -> tuple[dict[str, str], dict[str, ET.Element]]:
    """Parse token definitions and XML macros from galaxy/macros.xml."""
    macros_root = ET.parse(_GALAXY_DIR / "macros.xml").getroot()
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


def _expand_macros_in_tree(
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
        seen.extend(_expand_macros_in_tree(child, xml_macros))
        idx += 1
    return seen


def _resolve_tokens(text: str, tokens: dict[str, str]) -> str:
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


def _write_paired_bam(path: Path, contigs: tuple[tuple[str, int], ...]) -> None:
    """Write a minimal coordinate-sorted, indexed paired-end BAM fixture."""
    seq = "ACGT" * 25
    qual = pysam.qualitystring_to_array("I" * len(seq))
    reads: list[pysam.AlignedSegment] = []
    for ref_id, (_, length) in enumerate(contigs):
        for idx, pos in enumerate(range(0, length - 200, 125)):
            mate_pos = pos + 50
            tlen = 150
            for flag, start, mpos, isize in (
                (0x1 | 0x2 | 0x40, pos, mate_pos, tlen),
                (0x1 | 0x2 | 0x80, mate_pos, pos, -tlen),
            ):
                rec = pysam.AlignedSegment()
                rec.query_name = f"pair_{ref_id}_{idx}"
                rec.query_sequence = seq
                rec.flag = flag
                rec.reference_id = ref_id
                rec.reference_start = start
                rec.mapping_quality = 60
                rec.cigar = ((0, len(seq)),)
                rec.next_reference_id = ref_id
                rec.next_reference_start = mpos
                rec.template_length = isize
                rec.query_qualities = qual
                reads.append(rec)
    write_test_bam(path, reads, contigs=contigs, index=True)


def _run_ccnv(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Execute the `ccnv` CLI inside `cwd` for one staged Galaxy job directory."""
    return subprocess.run(
        [sys.executable, "-m", "ccnv.cli", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _cli_long_options(subcommand: str) -> set[str]:
    """Return every registered CLI long flag for a Typer subcommand."""
    root_cmd = typer.main.get_command(app)
    if not isinstance(root_cmd, typer.core.TyperGroup):
        raise TypeError("Expected TyperGroup from ccnv.cli.app")
    cmd = root_cmd.commands[subcommand]
    flags: set[str] = set()
    for param in cmd.params:
        for opt in (*param.opts, *param.secondary_opts):
            if opt.startswith("--"):
                flags.add(opt)
    return flags


def _collect_section_fields(inputs_el: ET.Element) -> dict[str, set[str]]:
    """Collect Galaxy section names mapped to their child parameter names."""
    section_fields: dict[str, set[str]] = {}
    for child in inputs_el:
        if child.tag == "section":
            sec_name = child.attrib["name"]
            section_fields[sec_name] = {
                _param_galaxy_name(sub) for sub in child.iter("param")
            }
    return section_fields


def _param_galaxy_name(param_el: ET.Element) -> str:
    """Resolve Galaxy's parameter identifier from name or argument attribute."""
    if "name" in param_el.attrib:
        return param_el.attrib["name"]
    arg = param_el.attrib["argument"]
    return arg.lstrip("-").replace("-", "_")


_CHEETAH_VAR_RE = re.compile(
    r"\$\{([^}]+)\}|\$([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)"
)


class _AttrDict(dict[str, object]):
    """Dictionary exposing keys as attributes for Galaxy Cheetah evaluation."""

    def __getattr__(self, key: str) -> object:
        try:
            return self[key]
        except KeyError as err:
            raise AttributeError(key) from err


class _GalaxyDataset:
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
        self.metadata = _AttrDict(
            bam_index=str(bam_index) if bam_index is not None else None,
            cram_index=str(cram_index) if cram_index is not None else None,
        )

    def __str__(self) -> str:
        return self.path

    def __bool__(self) -> bool:
        return bool(self.path)

    def is_of_type(self, candidate: str) -> bool:
        return self.fmt == candidate


_CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.In: lambda a, b: operator.contains(b, a),
    ast.NotIn: lambda a, b: not operator.contains(b, a),
}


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


def _render_cheetah_command(
    xml_name: str, context: dict[str, object], *, xml_dir: Path = _GALAXY_DIR
) -> str:
    """Expand XML macros/tokens and evaluate Cheetah directives in <command>."""
    tokens, xml_macros = _load_macros()
    root = ET.parse(xml_dir / xml_name).getroot()
    _expand_macros_in_tree(root, xml_macros)
    cmd_el = root.find("command")
    if cmd_el is None or cmd_el.text is None:
        raise AssertionError(f"Missing <command> in {xml_name}")
    template = _resolve_tokens(cmd_el.text, tokens)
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


def _run_rendered_galaxy_command(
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


def _command_cases(
    store: Path,
) -> list[tuple[str, str, str, dict[str, object], str | None]]:
    for fname, payload in (
        ("align.dat", b"BAM\x01"),
        ("index_bai.dat", b"BAI\x01\x00\x00\x00\x00"),
        ("index_csi.dat", b"\x1f\x8b\x08\x04TRUNCATED"),
        ("ref_fa.dat", b">chr1\nACGT\n"),
        ("ref_fa.dat.fai", b"chr1\t4\t6\t4\t5\n"),
        ("map_bw.dat", b"\x26\xfc\x8f\x88"),
        ("gc_bed.dat", b"chr1\t0\t100\t0.5\n"),
        ("cyto.dat", gzip.compress(b"chr1\t0\t100\tp1\tgneg\n")),
        ("sample_ccnv.dat", b"PAR1"),
        ("ref_ccnv.dat", b"PAR1"),
    ):
        (store / fname).write_bytes(payload)

    bam_bai = _GalaxyDataset(
        store / "align.dat", "bam", bam_index=store / "index_bai.dat"
    )
    bam_csi = _GalaxyDataset(
        store / "align.dat", "bam", bam_index=store / "index_csi.dat"
    )
    dat_sample = _GalaxyDataset(store / "sample_ccnv.dat", "parquet")
    dat_ref = _GalaxyDataset(store / "ref_ccnv.dat", "parquet")
    fa_none = _AttrDict(fasta_select="none")
    fa_cached = _AttrDict(
        fasta_select="cached",
        fasta_cached=_AttrDict(fields=_AttrDict(path=str(store / "ref_fa.dat"))),
    )
    cov_min = _AttrDict(mappability=None, gc=None, min_mappability="0.5")
    cov_max = _AttrDict(
        mappability=_GalaxyDataset(store / "map_bw.dat", "bigwig"),
        gc=_GalaxyDataset(store / "gc_bed.dat", "bed"),
        min_mappability="0.6",
    )

    def _ad(spec: str, **extra: object) -> _AttrDict:
        res = _AttrDict(extra)
        for pair in spec.split(";"):
            if pair:
                k, v = pair.split("=", 1)
                res[k] = v
        return res

    flt_min = _ad(
        "min_mapq=1;keep_duplicates=;keep_secondary=;keep_supplementary=;allow_improper_pairs="
    )
    flt_max = _ad(
        "min_mapq=20;keep_duplicates=--keep-duplicates;keep_secondary=--keep-secondary;keep_supplementary=--keep-supplementary;allow_improper_pairs=--allow-improper-pairs"
    )
    ctg_min = _ad("autosomal_contig=;sex_contig=;sex_signal_contig=;sex_cutoff=")
    ctg_max = _ad(
        "autosomal_contig=chr1,chr2;sex_contig=chrX,chrY;sex_signal_contig=chrY;sex_cutoff=0.005"
    )
    adv_min = _ad(
        "pca_components=;max_batch_memory_mb=256;min_cohort_size=10;min_sex_group_size=5;qc_report=--qc-report"
    )
    adv_max = _ad(
        "pca_components=8;max_batch_memory_mb=512;min_cohort_size=12;min_sex_group_size=4;qc_report=--no-qc-report"
    )
    call_min = _ad(
        "penalty=1.0;z_threshold=3.0;ratio_threshold=;min_reference_bins=3;mask_repeats=3;max_blacklist_gap=2000000"
    )
    call_max = _ad(
        "penalty=1.2;z_threshold=3.5;ratio_threshold=0.15;min_reference_bins=4;mask_repeats=2;max_blacklist_gap=1500000"
    )
    deliv_min = _ad(
        "plot=--no-plot;vcf=--no-vcf;bins_vcf=--no-bins-vcf", cytobands=None
    )
    deliv_max = _ad(
        "plot=--plot;vcf=--vcf;bins_vcf=--bins-vcf",
        cytobands=_GalaxyDataset(store / "cyto.dat", "bed"),
    )
    src_min = _AttrDict(source_type="cohort_collection", samples=[dat_sample])
    src_max = _AttrDict(
        source_type="cohort_annotated",
        entries=[_ad("sex=M;ff=0.12", sample=dat_sample)],
    )
    e0 = _ad(
        "bin_size=5000;all_contigs=;loglevel=WARNING",
        alignment=bam_bai,
        fasta_cond=fa_none,
        filters=flt_min,
    )
    e1 = _ad(
        "bin_size=10000;all_contigs=--all-contigs;loglevel=INFO",
        alignment=bam_csi,
        fasta_cond=fa_cached,
        filters=flt_max,
    )
    r0 = _ad(
        "bin_size=5000;loglevel=WARNING",
        source_cond=src_min,
        mode_cond=_ad("mode=germline"),
        covariates=cov_min,
        contigs=ctg_min,
        advanced=adv_min,
    )
    r1 = _ad(
        "bin_size=5000;loglevel=DEBUG",
        source_cond=src_max,
        mode_cond=_ad("mode=prenatal;prenatal_binsize=100000"),
        covariates=cov_max,
        contigs=ctg_max,
        advanced=adv_max,
    )
    q0 = _ad("loglevel=WARNING", reference=dat_ref)
    q1 = _ad("loglevel=INFO", reference=dat_ref)
    p0 = _ad(
        "loglevel=WARNING",
        sample=bam_bai,
        reference=dat_ref,
        mode_cond=_ad("mode=germline;sex=autosomal"),
        fasta_cond=fa_none,
        covariates=cov_min,
        calling=call_min,
        deliverables=deliv_min,
    )
    p1 = _ad(
        "loglevel=DEBUG",
        sample=bam_csi,
        reference=dat_ref,
        mode_cond=_ad("mode=prenatal;twins=--twins"),
        fasta_cond=fa_cached,
        covariates=cov_max,
        calling=call_max,
        deliverables=deliv_max,
    )
    p_no_plot_cyto = _AttrDict(
        p0,
        sample=dat_sample,
        deliverables=_AttrDict(deliv_min, cytobands=deliv_max["cytobands"]),
    )
    r_dash = _AttrDict(
        r0,
        contigs=_ad(
            "autosomal_contig=-ctg1,-ctg2;sex_contig=-sexX;sex_signal_contig=-h;sex_cutoff="
        ),
    )
    return [
        ("extract_min", "ccnv_extract.xml", "extract", e0, "input.bam.bai"),
        ("extract_max_csi", "ccnv_extract.xml", "extract", e1, "input.bam.csi"),
        ("reference_min", "ccnv_reference.xml", "reference", r0, None),
        ("reference_max", "ccnv_reference.xml", "reference", r1, None),
        ("reference_dash_contigs", "ccnv_reference.xml", "reference", r_dash, None),
        ("ref_qc_min", "ccnv_ref_qc.xml", "ref-qc", q0, None),
        ("ref_qc_max", "ccnv_ref_qc.xml", "ref-qc", q1, None),
        ("predict_min", "ccnv_predict.xml", "predict", p0, "sample.bam.bai"),
        ("predict_no_plot_cyto", "ccnv_predict.xml", "predict", p_no_plot_cyto, None),
        ("predict_max_csi", "ccnv_predict.xml", "predict", p1, "sample.bam.csi"),
    ]


class TestGalaxyToolSuite(unittest.TestCase):
    """Validate Galaxy ToolShed metadata, tool XMLs, CLI parity, and .dat staging."""

    def test_shed_yaml_and_macros_valid(self) -> None:
        shed_path = _GALAXY_DIR / ".shed.yml"
        self.assertTrue(shed_path.is_file(), "galaxy/.shed.yml must exist")
        shed = yaml.safe_load(shed_path.read_text(encoding="utf-8"))
        self.assertIsInstance(shed, dict)
        for key in (
            "name",
            "owner",
            "description",
            "homepage_url",
            "remote_repository_url",
            "type",
            "categories",
            "auto_tool_repositories",
            "suite",
        ):
            self.assertIn(key, shed, f"Missing {key!r} in galaxy/.shed.yml")
        self.assertEqual(shed["name"], "ccnv")
        self.assertEqual(shed["suite"]["name"], "suite_ccnv")
        self.assertEqual(shed["suite"]["type"], "repository_suite_definition")

        tokens, xml_macros = _load_macros()
        self.assertEqual(tokens["@TOOL_VERSION@"], ccnv.__version__)
        self.assertIn("@STAGE_OPTIONAL_FASTA@", tokens)
        self.assertIn("@STAGE_COVARIATE_TRACKS@", tokens)
        for required_macro in (
            "biotools",
            "requirements",
            "version_command",
            "stdio",
            "loglevel_param",
            "optional_fasta_macro",
            "covariate_tracks_macro",
            "citations",
        ):
            self.assertIn(
                required_macro, xml_macros, f"Missing macro {required_macro!r}"
            )
        citations_txt = ET.tostring(xml_macros["citations"], encoding="unicode")
        self.assertIn("10.1093/nar/gky1263", citations_txt)
        self.assertNotIn("10.1093/nar/gkz140", citations_txt)
        pred_root = ET.parse(_GALAXY_DIR / "ccnv_predict.xml").getroot()
        plot_p = next(
            p for p in pred_root.iter("param") if p.get("argument") == "--plot"
        )
        for txt in (
            plot_p.get("label", "") + " " + plot_p.get("help", ""),
            pred_root.findtext("help") or "",
        ):
            self.assertIn("self-contained offline", txt.lower())
            self.assertIn("aberrations table", txt.lower())
            self.assertIn("<sample>_aberrations.tsv", txt)

    def test_all_tool_xmls_parse_expand_and_resolve_tokens(self) -> None:
        tokens, xml_macros = _load_macros()
        for filename in _TOOL_SUBCOMMANDS:
            xml_path = _GALAXY_DIR / filename
            self.assertTrue(xml_path.is_file(), f"Missing {filename}")
            root = ET.parse(xml_path).getroot()
            self.assertEqual(root.tag, "tool")
            for attr in ("id", "name", "version", "profile"):
                self.assertIn(attr, root.attrib, f"Missing {attr!r} in {filename}")
                resolved_attr = _resolve_tokens(root.attrib[attr], tokens)
                self.assertNotRegex(
                    resolved_attr,
                    r"@[A-Z0-9_]+@",
                    f"Unresolved token in {filename} attribute {attr}",
                )

            used_macros = _expand_macros_in_tree(root, xml_macros)
            for m in used_macros:
                self.assertIn(m, xml_macros, f"Undefined macro {m!r} in {filename}")

            for tag in (
                "description",
                "requirements",
                "stdio",
                "version_command",
                "command",
                "inputs",
                "outputs",
                "tests",
                "help",
                "citations",
            ):
                self.assertIsNotNone(
                    root.find(tag),
                    f"Missing <{tag}> section after expansion in {filename}",
                )

            cmd_el = root.find("command")
            self.assertIsNotNone(cmd_el)
            if cmd_el is not None:
                expanded_cmd = _resolve_tokens(cmd_el.text or "", tokens)
                self.assertNotRegex(
                    expanded_cmd,
                    r"@[A-Z0-9_]+@",
                    f"Unresolved @TOKEN@ in <command> of {filename}",
                )
                self.assertIn("ccnv ", expanded_cmd)

            inputs_el = root.find("inputs")
            outputs_el = root.find("outputs")
            if inputs_el is not None and outputs_el is not None:
                section_fields = _collect_section_fields(inputs_el)
                for filter_el in outputs_el.findall(".//filter"):
                    expr = filter_el.text or ""
                    for sec_name, key_name in re.findall(
                        r"([A-Za-z0-9_]+)\['([A-Za-z0-9_]+)'\]", expr
                    ):
                        self.assertIn(
                            sec_name,
                            section_fields,
                            f"Filter references missing section {sec_name!r} in {filename}",
                        )
                        self.assertIn(
                            key_name,
                            section_fields[sec_name],
                            f"Filter references missing param {sec_name}[{key_name!r}] in {filename}",
                        )

    def test_bidirectional_cli_flag_parity(self) -> None:
        tokens, xml_macros = _load_macros()
        for filename, subcmd in _TOOL_SUBCOMMANDS.items():
            cli_flags = _cli_long_options(subcmd)
            root = ET.parse(_GALAXY_DIR / filename).getroot()
            _expand_macros_in_tree(root, xml_macros)

            cmd_el = root.find("command")
            inputs_el = root.find("inputs")
            if cmd_el is None or inputs_el is None:
                self.fail(f"Expected command and inputs elements in {filename}")
            expanded_cmd = _resolve_tokens(cmd_el.text or "", tokens)

            xml_flags_in_cmd: set[str] = set()
            for tok in re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", expanded_cmd):
                xml_flags_in_cmd.add(tok)

            xml_bool_flags: set[str] = set()
            for param_el in inputs_el.iter("param"):
                for attr in ("truevalue", "falsevalue"):
                    val = param_el.attrib.get(attr, "").strip()
                    if val.startswith("--"):
                        xml_bool_flags.add(val)

            wrapped_flags = xml_flags_in_cmd | xml_bool_flags
            missing = sorted(cli_flags - wrapped_flags)
            extra = sorted(wrapped_flags - cli_flags)
            self.assertEqual(
                missing,
                [],
                f"CLI flags for `ccnv {subcmd}` missing in {filename}: {missing}",
            )
            self.assertEqual(
                extra,
                [],
                f"Unknown CLI flags found in {filename} for `ccnv {subcmd}`: {extra}",
            )

    def test_galaxy_dat_staging_and_declared_outputs_end_to_end(self) -> None:
        def _outputs(xml_name: str) -> list[str]:
            root_el = ET.parse(_GALAXY_DIR / xml_name).getroot()
            return [
                d.attrib["from_work_dir"] for d in root_el.findall("./outputs/data")
            ]

        extract_outputs = _outputs("ccnv_extract.xml")
        ref_outputs = _outputs("ccnv_reference.xml")
        ref_qc_outputs = _outputs("ccnv_ref_qc.xml")
        predict_outputs = _outputs("ccnv_predict.xml")

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            galaxy_store = root / "galaxy_datasets"
            galaxy_store.mkdir()

            source_bam = galaxy_store / "dataset_bam.bam"
            _write_paired_bam(source_bam, _CONTIGS)
            dat_bam = galaxy_store / "dataset_001.dat"
            dat_bai = galaxy_store / "dataset_002.dat"
            shutil.copy2(source_bam, dat_bam)
            shutil.copy2(Path(f"{source_bam}.bai"), dat_bai)

            extract_work = root / "work_extract"
            extract_work.mkdir()
            (extract_work / "input.bam").symlink_to(dat_bam)
            (extract_work / "input.bam.bai").symlink_to(dat_bai)
            proc_ext = _run_ccnv(
                extract_work,
                "extract",
                "input.bam",
                "--prefix=out_sample",
                f"--bin-size={_BIN_SIZE}",
                "--threads=1",
            )
            self.assertEqual(proc_ext.returncode, 0, msg=proc_ext.stderr)
            for out_rel in extract_outputs:
                self.assertTrue(
                    (extract_work / out_rel).is_file(), f"Missing {out_rel}"
                )

            rng = np.random.default_rng(7)
            cohort_dats: list[Path] = []
            for idx in range(10):
                dat_sample = galaxy_store / f"cohort_{idx}.dat"
                counts: list[int] = []
                contigs: list[str] = []
                starts: list[int] = []
                ends: list[int] = []
                is_male = idx >= 5
                sex_bases = {
                    "chr1": 100,
                    "chr2": 100,
                    "chrX": 50 if is_male else 100,
                    "chrY": 50 if is_male else 0,
                }
                for cname, clen in _CONTIGS:
                    n_bins = clen // _BIN_SIZE
                    base = sex_bases[cname]
                    vals = np.maximum(
                        1 if base > 0 else 0, base + rng.integers(-6, 7, size=n_bins)
                    )
                    for b in range(n_bins):
                        contigs.append(cname)
                        starts.append(b * _BIN_SIZE)
                        ends.append((b + 1) * _BIN_SIZE)
                        counts.append(int(vals[b]))
                write_synthetic_sample(
                    dat_sample,
                    counts,
                    contigs=contigs,
                    starts=starts,
                    ends=ends,
                    contig_lengths=dict(_CONTIGS),
                    bin_size=_BIN_SIZE,
                )
                cohort_dats.append(dat_sample)

            ref_work = root / "work_reference"
            (ref_work / "samples").mkdir(parents=True)
            entries_collection: list[dict[str, object]] = []
            entries_annotated: list[dict[str, object]] = []
            for idx, dat_path in enumerate(cohort_dats):
                staged = ref_work / "samples" / f"sample_{idx}.ccnv"
                staged.symlink_to(dat_path)
                rel_s = f"samples/sample_{idx}.ccnv"
                entries_collection.append({"filepath": rel_s})
                entries_annotated.append(
                    {
                        "filepath": rel_s,
                        "sex": "F" if idx < 5 else "M",
                        "ff": None if idx < 5 else 0.12,
                    }
                )

            annotated_json = ref_work / "samplesheet_annotated.json"
            annotated_json.write_text(json.dumps(entries_annotated), encoding="utf-8")
            loaded_ann = load_samplesheet(annotated_json)
            self.assertEqual(len(loaded_ann), 10)
            self.assertEqual(loaded_ann[0].sex, "F")
            self.assertIsNone(loaded_ann[0].ff)
            self.assertEqual(loaded_ann[5].sex, "M")
            self.assertAlmostEqual(loaded_ann[5].ff or 0.0, 0.12)

            collection_json = ref_work / "samplesheet.json"
            collection_json.write_text(json.dumps(entries_collection), encoding="utf-8")
            loaded_col = load_samplesheet(collection_json)
            self.assertEqual(len(loaded_col), 10)

            proc_ref = _run_ccnv(
                ref_work,
                "reference",
                "--samplesheet=samplesheet.json",
                "--prefix=out_ref",
                f"--bin-size={_BIN_SIZE}",
                "--min-cohort-size=10",
                "--min-sex-group-size=2",
                "--threads=1",
            )
            self.assertEqual(proc_ref.returncode, 0, msg=proc_ref.stderr)
            for out_rel in ref_outputs:
                self.assertTrue((ref_work / out_rel).is_file(), f"Missing {out_rel}")

            dat_ref = galaxy_store / "dataset_ref.dat"
            shutil.copy2(ref_work / "out_ref.ccnv", dat_ref)

            ref_qc_work = root / "work_ref_qc"
            ref_qc_work.mkdir()
            (ref_qc_work / "reference.ccnv").symlink_to(dat_ref)
            proc_qc = _run_ccnv(
                ref_qc_work, "ref-qc", "reference.ccnv", "--prefix=out_ref"
            )
            self.assertEqual(proc_qc.returncode, 0, msg=proc_qc.stderr)
            for out_rel in ref_qc_outputs:
                qc_file = ref_qc_work / out_rel
                self.assertTrue(qc_file.is_file(), f"Missing ref-qc output {out_rel}")
                payload = json.loads(qc_file.read_text(encoding="utf-8"))
                self.assertIn(payload["overall_verdict"], {"PASS", "WARN", "FAIL"})
                self.assertEqual(payload["parameters"]["bin_size"], _BIN_SIZE)

            dat_query = galaxy_store / "dataset_query.dat"
            shutil.copy2(cohort_dats[0], dat_query)
            pred_work = root / "work_predict"
            pred_work.mkdir()
            (pred_work / "sample.ccnv").symlink_to(dat_query)
            (pred_work / "reference.ccnv").symlink_to(dat_ref)
            proc_pred = _run_ccnv(
                pred_work,
                "predict",
                "sample.ccnv",
                "reference.ccnv",
                "--prefix=out_pred",
                "--mode=germline",
                "--sex=autosomal",
                "--plot",
                "--vcf",
                "--bins-vcf",
                "--threads=1",
            )
            self.assertEqual(proc_pred.returncode, 0, msg=proc_pred.stderr)

            for stem in ("bins", "segments", "calls"):
                gz_path = pred_work / f"out_pred_{stem}.bed.gz"
                bed_path = pred_work / f"out_pred_{stem}.bed"
                with gzip.open(gz_path, "rb") as src, bed_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

            for out_rel in predict_outputs:
                out_file = pred_work / out_rel
                self.assertTrue(
                    out_file.is_file() and out_file.stat().st_size > 0,
                    f"Missing or empty predict output {out_rel}",
                )
            self.assertTrue(
                (pred_work / "out_pred_segments.bed")
                .read_text(encoding="utf-8")
                .startswith("#contig\tstart\tend\t")
            )
            with gzip.open(
                pred_work / "out_pred_segments.vcf.gz", "rt", encoding="utf-8"
            ) as vcf_h:
                self.assertTrue(vcf_h.readline().startswith("##fileformat=VCFv4.2"))
            pred_qc = json.loads(
                (pred_work / "out_pred_qc.json").read_text(encoding="utf-8")
            )
            self.assertIn("sex", pred_qc)
            self.assertIn(
                "<html",
                (pred_work / "out_pred_plot.html").read_text(encoding="utf-8").lower(),
            )

    def test_gc_macro_excludes_unsupported_wig_format(self) -> None:
        _, xml_macros = _load_macros()
        cov_macro = xml_macros["covariate_tracks_macro"]
        gc_params = [
            p for p in cov_macro.iter("param") if p.attrib.get("argument") == "--gc"
        ]
        self.assertEqual(len(gc_params), 1)
        formats = {
            f.strip().lower()
            for f in gc_params[0].attrib.get("format", "").split(",")
            if f.strip()
        }
        self.assertNotIn("wig", formats)
        self.assertNotRegex(gc_params[0].attrib.get("help", ""), r"(?i)\bwig\b")

    def test_all_tool_commands_execute_minimal_maximal_and_detect_csi_index(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Path(tmpdir) / "store"
            store.mkdir()
            for (
                label,
                xml_name,
                expected_subcmd,
                ctx,
                expected_index_link,
            ) in _command_cases(store):
                with self.subTest(case=label):
                    work_dir = Path(tmpdir) / f"work_{label}"
                    work_dir.mkdir()
                    rendered = _render_cheetah_command(xml_name, ctx)
                    proc, argv = _run_rendered_galaxy_command(rendered, work_dir)
                    self.assertEqual(
                        proc.returncode, 0, msg=f"{label}: {proc.stderr}\n{rendered}"
                    )
                    self.assertEqual(argv[0], expected_subcmd)
                    self.assertIn("--prefix", argv)
                    self.assertIn("--loglevel", argv)
                    self.assertNotIn("", argv)
                    if xml_name == "ccnv_reference.xml":
                        self.assertGreaterEqual(
                            len(load_samplesheet(work_dir / "samplesheet.json")), 1
                        )
                    if label == "reference_dash_contigs":
                        self.assertTrue(
                            {
                                "--autosomal-contig=-ctg1",
                                "--autosomal-contig=-ctg2",
                                "--sex-contig=-sexX",
                                "--sex-signal-contig=-h",
                            }.issubset(argv)
                        )
                        self.assertNotIn("-h", argv)
                    if label == "predict_no_plot_cyto":
                        self.assertEqual(
                            (
                                "--no-plot" in argv,
                                "--cytobands" in argv,
                                (work_dir / "cytobands.bed.gz").exists(),
                            ),
                            (True, False, False),
                        )
                    if expected_index_link is not None:
                        self.assertTrue((work_dir / expected_index_link).is_symlink())
                        alt_ext = (
                            ".bai" if expected_index_link.endswith(".csi") else ".csi"
                        )
                        alt_link = expected_index_link.rsplit(".", 1)[0] + alt_ext
                        self.assertFalse((work_dir / alt_link).exists())

            bad_work = Path(tmpdir) / "work_multiline_if"
            bad_work.mkdir()
            (Path(tmpdir) / "bad_tool.xml").write_text(
                "<tool><command><![CDATA[\n"
                "if [ -f ref.fa ]\nthen\n    ccnv ref-qc ref.ccnv\nfi\n"
                "]]></command></tool>\n",
                encoding="utf-8",
            )
            bad_cmd = _render_cheetah_command("bad_tool.xml", {}, xml_dir=Path(tmpdir))
            bad_proc, _ = _run_rendered_galaxy_command(bad_cmd, bad_work)
            self.assertNotEqual(bad_proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
