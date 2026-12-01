"""AST contract tests for Python API docstrings, _core.pyi parity, and architecture Mermaid DAGs."""

from __future__ import annotations

import ast
import inspect
import itertools
import re
import unittest
from pathlib import Path

import ccnv._core as core_mod

_SKIPPED_TIER_TOKENS: frozenset[str] = frozenset(
    {"Typer commands", "lazy aliases", "Rust PyO3: noodles + bigtools"}
)
_LAZY_ROOT_ALIASES: dict[str, str] = {
    "run_extract": "extract.run",
    "run_reference": "reference.run",
    "run_reference_qc": "ref_qc.run_reference_qc",
    "run_predict": "predict.run",
}


def _is_overload(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr == "overload":
            return True
    return False


def _param_tokens(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, *, is_method: bool = False
) -> tuple[str, ...]:
    raw_posonly = list(fn.args.posonlyargs)
    raw_regular = list(fn.args.args)
    all_positional = raw_posonly + raw_regular
    n_defaults = len(fn.args.defaults)
    default_flags = [False] * (len(all_positional) - n_defaults) + [True] * n_defaults
    posonly_pairs = list(
        zip(raw_posonly, default_flags[: len(raw_posonly)], strict=True)
    )
    regular_pairs = list(
        zip(raw_regular, default_flags[len(raw_posonly) :], strict=True)
    )
    if is_method and regular_pairs and regular_pairs[0][0].arg in {"self", "cls"}:
        regular_pairs = regular_pairs[1:]
    elif is_method and posonly_pairs and posonly_pairs[0][0].arg in {"self", "cls"}:
        posonly_pairs = posonly_pairs[1:]
    parts = [f"{arg.arg}=" if has_def else arg.arg for arg, has_def in posonly_pairs]
    if posonly_pairs:
        parts.append("/")
    parts.extend(
        f"{arg.arg}=" if has_def else arg.arg for arg, has_def in regular_pairs
    )
    if fn.args.vararg is not None:
        parts.append(f"*{fn.args.vararg.arg}")
    elif fn.args.kwonlyargs:
        parts.append("*")
    for arg, kw_def in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=True):
        parts.append(f"{arg.arg}=" if kw_def is not None else arg.arg)
    if fn.args.kwarg is not None:
        parts.append(f"**{fn.args.kwarg.arg}")
    return tuple(parts)


def _runtime_param_tokens(sig: inspect.Signature) -> tuple[str, ...]:
    posonly: list[str] = []
    regular: list[str] = []
    vararg: str | None = None
    kwonly: list[str] = []
    kwarg: str | None = None
    for param in sig.parameters.values():
        tok = (
            f"{param.name}="
            if param.default is not inspect.Parameter.empty
            else param.name
        )
        if param.kind == inspect.Parameter.POSITIONAL_ONLY:
            posonly.append(tok)
        elif param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
            regular.append(tok)
        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            vararg = f"*{param.name}"
        elif param.kind == inspect.Parameter.KEYWORD_ONLY:
            kwonly.append(tok)
        elif param.kind == inspect.Parameter.VAR_KEYWORD:
            kwarg = f"**{param.name}"
    parts = list(posonly)
    if posonly:
        parts.append("/")
    parts.extend(regular)
    if vararg is not None:
        parts.append(vararg)
    elif kwonly:
        parts.append("*")
    parts.extend(kwonly)
    if kwarg is not None:
        parts.append(kwarg)
    return tuple(parts)


class TestApiDocsContracts(unittest.TestCase):
    repo_root: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parent.parent

    def test_public_api_docstrings_and_core_stub_sync(self) -> None:
        """Verify 100% module/public symbol docstrings for starlight-pydocs and ccnv._core <-> _core.pyi parity."""
        core_stub = self.repo_root / "src" / "ccnv" / "_core.pyi"
        self.assertTrue(core_stub.is_file(), "src/ccnv/_core.pyi must exist")
        source_paths = sorted((self.repo_root / "src" / "ccnv").rglob("*.py")) + [
            core_stub
        ]

        missing_docs: list[str] = []
        docstring_hazards: list[str] = []

        def check_doc_str(qual: str, doc: str | None) -> None:
            if not doc or not doc.strip():
                missing_docs.append(qual)
                return
            no_code = re.sub(r"(`+)([^`]+?)\1", "", doc, flags=re.DOTALL)
            if "$" in no_code or re.search(r"<[A-Za-z][^>]*>", no_code):
                docstring_hazards.append(qual)

        for src_path in source_paths:
            rel = src_path.relative_to(self.repo_root).as_posix()
            tree = ast.parse(
                src_path.read_text(encoding="utf-8"), filename=str(src_path)
            )
            check_doc_str(f"{rel}:<module>", ast.get_docstring(tree))

            body = tree.body
            for idx, node in enumerate(body):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if _is_overload(node) or node.name.startswith("_"):
                        continue
                    check_doc_str(f"{rel}:{node.name}", ast.get_docstring(node))
                elif isinstance(node, ast.ClassDef):
                    if node.name.startswith("_"):
                        continue
                    check_doc_str(f"{rel}:{node.name}", ast.get_docstring(node))
                    for member in node.body:
                        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            if _is_overload(member) or member.name.startswith("_"):
                                continue
                            check_doc_str(
                                f"{rel}:{node.name}.{member.name}",
                                ast.get_docstring(member),
                            )
                elif (
                    src_path == core_stub
                    and isinstance(node, ast.AnnAssign)
                    and isinstance(node.target, ast.Name)
                    and not node.target.id.startswith("_")
                ):
                    next_stmt = body[idx + 1] if idx + 1 < len(body) else None
                    attr_doc = (
                        next_stmt.value.value
                        if isinstance(next_stmt, ast.Expr)
                        and isinstance(next_stmt.value, ast.Constant)
                        and isinstance(next_stmt.value.value, str)
                        else None
                    )
                    check_doc_str(f"{rel}:{node.target.id}", attr_doc)

        self.assertEqual(
            missing_docs,
            [],
            f"Undocumented modules or public symbols for starlight-pydocs: {missing_docs}",
        )
        self.assertEqual(
            docstring_hazards,
            [],
            f"Unescaped '$' or raw '<tag>' in docstrings: {docstring_hazards}",
        )

        stub_tree = ast.parse(
            core_stub.read_text(encoding="utf-8"), filename=str(core_stub)
        )
        stub_all: list[str] = []
        stub_sigs: dict[str, tuple[str, ...]] = {}
        for node in stub_tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "__all__"
                and isinstance(node.value, (ast.List, ast.Tuple))
            ):
                stub_all = [
                    elt.value
                    for elt in node.value.elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                ]
            elif isinstance(node, ast.FunctionDef) and not _is_overload(node):
                stub_sigs[node.name] = _param_tokens(node, is_method=False)

        runtime_all = list(getattr(core_mod, "__all__", ()))
        self.assertEqual(
            set(stub_all),
            set(runtime_all),
            "src/ccnv/_core.pyi __all__ drifted from compiled ccnv._core.__all__",
        )
        for name in runtime_all:
            obj = getattr(core_mod, name)
            if callable(obj):
                self.assertIn(
                    name, stub_sigs, f"Callable {name!r} missing from _core.pyi"
                )
                self.assertEqual(
                    stub_sigs[name],
                    _runtime_param_tokens(inspect.signature(obj)),
                    f"Signature drift between ccnv._core.{name} and src/ccnv/_core.pyi",
                )

    def test_api_doc_mermaid_dags_match_codebase_call_graph(self) -> None:
        """Verify Mermaid tier and pipeline DAGs in architecture.md match actual codebase modules and calls."""
        arch_path = (
            self.repo_root / "docs" / "src" / "content" / "docs" / "architecture.md"
        )
        self.assertTrue(arch_path.is_file(), f"{arch_path} must exist")
        arch_text = arch_path.read_text(encoding="utf-8")

        prose_without_fences = re.sub(r"```.*?```", "", arch_text, flags=re.DOTALL)
        for cited_path in re.findall(
            r"`((?:src|crates)/[A-Za-z0-9_./-]+)`", prose_without_fences
        ):
            self.assertTrue(
                (self.repo_root / cited_path).exists(),
                f"Cited source path in architecture.md does not exist: {cited_path}",
            )

        mermaid_blocks = re.findall(
            r"```mermaid\nflowchart\b[^\n]*\n(.*?)```", arch_text, flags=re.DOTALL
        )
        self.assertGreaterEqual(
            len(mermaid_blocks),
            5,
            "architecture.md must contain all 5 architecture and pipeline Mermaid DAGs",
        )

        src_root = self.repo_root / "src" / "ccnv"
        existing_modules: set[str] = set()
        for path in src_root.rglob("*.py"):
            rel_mod = (
                path.relative_to(self.repo_root / "src").with_suffix("").as_posix()
            )
            dot_mod = rel_mod.replace("/", ".")
            existing_modules.add(dot_mod.removesuffix(".__init__"))
            existing_modules.add(dot_mod)
        existing_modules.add("ccnv._core")

        tier_block = mermaid_blocks[0]
        for label in re.findall(r'\["([^"]+)"\]', tier_block):
            head = label.split("(", 1)[0].strip()
            if head.startswith("ccnv.") and head not in existing_modules:
                self.fail(f"Tier DAG references missing package/module {head!r}")
            paren_match = re.search(r"\(([^)]+)\)", label)
            if not paren_match:
                continue
            paren_text = paren_match.group(1).strip()
            if paren_text in _SKIPPED_TIER_TOKENS:
                continue
            base_pkg = head if head.startswith("ccnv.") else "ccnv"
            for mod_name in (item.strip() for item in paren_text.split(",")):
                target = f"{base_pkg}.{mod_name}"
                self.assertIn(
                    target,
                    existing_modules,
                    f"Tier DAG references non-existent module {target!r}",
                )

        def collect_calls(fn_node: ast.AST, aliases: dict[str, str]) -> set[str]:
            called: set[str] = set()
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name):
                        name = sub.func.id
                        called.add(
                            _LAZY_ROOT_ALIASES.get(name, aliases.get(name, name))
                        )
                    elif isinstance(sub.func, ast.Attribute):
                        called.add(sub.func.attr)
            return called

        calls_by_qual: dict[str, set[str]] = {}
        short_to_quals: dict[str, set[str]] = {}
        source_paths = sorted(src_root.rglob("*.py")) + [src_root / "_core.pyi"]
        for src_path in source_paths:
            mod = (
                src_path.relative_to(self.repo_root / "src")
                .with_suffix("")
                .as_posix()
                .replace("/", ".")
                .removesuffix(".__init__")
            )
            tree = ast.parse(
                src_path.read_text(encoding="utf-8"), filename=str(src_path)
            )
            alias_map: dict[str, str] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    for imported in node.names:
                        if imported.asname:
                            alias_map[imported.asname] = (
                                f"{node.module}.{imported.name}"
                            )

            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qual = f"{mod}.{node.name}"
                    for key in (
                        node.name,
                        f"{src_path.stem}.{node.name}",
                        qual,
                        qual.removeprefix("ccnv."),
                    ):
                        short_to_quals.setdefault(key, set()).add(qual)
                    calls_by_qual[qual] = collect_calls(node, alias_map)
                elif isinstance(node, ast.ClassDef):
                    for member in node.body:
                        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            qual = f"{mod}.{node.name}.{member.name}"
                            for key in (
                                member.name,
                                f"{node.name}.{member.name}",
                                qual,
                                qual.removeprefix("ccnv."),
                            ):
                                short_to_quals.setdefault(key, set()).add(qual)
                            calls_by_qual[qual] = collect_calls(member, alias_map)

        def is_reachable(src_label: str, dst_label: str) -> bool:
            srcs: set[str] = set()
            for part in (p.strip() for p in src_label.split("/")):
                srcs.update(short_to_quals.get(part, set()))
            dsts: set[str] = set()
            for part in (p.strip() for p in dst_label.split("/")):
                dsts.update(short_to_quals.get(part, set()))
            if not srcs or not dsts:
                return False
            visited = set(srcs)
            stack = list(srcs)
            while stack:
                current = stack.pop()
                if current in dsts:
                    return True
                for callee_tok in calls_by_qual.get(current, ()):
                    for next_qual in short_to_quals.get(callee_tok, ()):
                        if next_qual not in visited:
                            visited.add(next_qual)
                            stack.append(next_qual)
            return False

        for dag_idx, dag_block in enumerate(mermaid_blocks[1:], start=2):
            node_labels: dict[str, str] = {}
            for raw_line in dag_block.splitlines():
                stripped = raw_line.strip()
                if stripped.startswith("subgraph "):
                    continue
                for node_id, node_label in re.findall(
                    r'([A-Za-z0-9_]+)\["([^"]+)"\]', stripped
                ):
                    node_labels[node_id] = node_label
                    for part in (p.strip() for p in node_label.split("/")):
                        self.assertIn(
                            part,
                            short_to_quals,
                            f"DAG 1.{dag_idx} node {node_id}[{node_label!r}] unresolved in codebase AST",
                        )

            for raw_line in dag_block.splitlines():
                stripped = raw_line.strip()
                if "-->" not in stripped:
                    continue
                chain_ids: list[str] = []
                for segment in stripped.split("-->"):
                    id_match = re.match(r"^\s*([A-Za-z0-9_]+)", segment)
                    self.assertIsNotNone(
                        id_match,
                        f"Malformed Mermaid edge in DAG 1.{dag_idx}: {stripped}",
                    )
                    if id_match is not None:
                        chain_ids.append(id_match.group(1))
                for src_id, dst_id in itertools.pairwise(chain_ids):
                    src_label = node_labels[src_id]
                    dst_label = node_labels[dst_id]
                    self.assertTrue(
                        is_reachable(src_label, dst_label),
                        f"DAG 1.{dag_idx} edge {src_label!r} --> {dst_label!r} has no path in codebase AST",
                    )
