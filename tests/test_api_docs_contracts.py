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
    "ccnv.run_extract": "ccnv.extract.run",
    "ccnv.run_reference": "ccnv.reference.run",
    "ccnv.run_reference_gc": "ccnv.ref_gc.run_reference_gc",
    "ccnv.run_reference_qc": "ccnv.ref_qc.run_reference_qc",
    "ccnv.run_predict": "ccnv.predict.run",
    "run_extract": "ccnv.extract.run",
    "run_reference": "ccnv.reference.run",
    "run_reference_gc": "ccnv.ref_gc.run_reference_gc",
    "run_reference_qc": "ccnv.ref_qc.run_reference_qc",
    "run_predict": "ccnv.predict.run",
}
_REQUIRED_ARCH_SECTIONS: tuple[str, ...] = (
    "### 1.1 ",
    "### 1.2 ",
    "### 1.3 ",
    "### 1.4 ",
    "### 1.5 ",
)
_MERMAID_ARROW_RE = re.compile(r"-->|-\.(?:\s*\"[^\"]*\"\s*)?\.->")


def _is_overload(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr == "overload":
            return True
    return False


def _format_stub_default(expr: ast.AST) -> str:
    if isinstance(expr, ast.Constant) and expr.value is Ellipsis:
        return "..."
    try:
        return repr(ast.literal_eval(expr))
    except (ValueError, SyntaxError):
        return ast.unparse(expr)


def _param_tokens(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, *, is_method: bool = False
) -> tuple[str, ...]:
    raw_posonly = list(fn.args.posonlyargs)
    raw_regular = list(fn.args.args)
    all_positional = raw_posonly + raw_regular
    n_defaults = len(fn.args.defaults)
    padded_defaults: list[ast.AST | None] = [None] * (
        len(all_positional) - n_defaults
    ) + list(fn.args.defaults)
    posonly_pairs = list(
        zip(raw_posonly, padded_defaults[: len(raw_posonly)], strict=True)
    )
    regular_pairs = list(
        zip(raw_regular, padded_defaults[len(raw_posonly) :], strict=True)
    )
    if is_method and regular_pairs and regular_pairs[0][0].arg in {"self", "cls"}:
        regular_pairs = regular_pairs[1:]
    elif is_method and posonly_pairs and posonly_pairs[0][0].arg in {"self", "cls"}:
        posonly_pairs = posonly_pairs[1:]
    parts = [
        f"{arg.arg}={_format_stub_default(d)}" if d is not None else arg.arg
        for arg, d in posonly_pairs
    ]
    if posonly_pairs:
        parts.append("/")
    parts.extend(
        f"{arg.arg}={_format_stub_default(d)}" if d is not None else arg.arg
        for arg, d in regular_pairs
    )
    if fn.args.vararg is not None:
        parts.append(f"*{fn.args.vararg.arg}")
    elif fn.args.kwonlyargs:
        parts.append("*")
    for arg, kw_def in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=True):
        parts.append(
            f"{arg.arg}={_format_stub_default(kw_def)}"
            if kw_def is not None
            else arg.arg
        )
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
            f"{param.name}={param.default!r}"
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


def _signatures_match(
    stub_tokens: tuple[str, ...], runtime_tokens: tuple[str, ...]
) -> bool:
    if len(stub_tokens) != len(runtime_tokens):
        return False
    for s_tok, r_tok in zip(stub_tokens, runtime_tokens, strict=True):
        if s_tok == r_tok:
            continue
        if s_tok.endswith("=...") and r_tok.startswith(s_tok[:-3]):
            continue
        return False
    return True


def _extract_mermaid_edges(block: str) -> list[tuple[str, str]]:
    edges: list[tuple[str, str]] = []
    for raw_line in block.splitlines():
        stripped = raw_line.strip()
        if not _MERMAID_ARROW_RE.search(stripped):
            continue
        chain_ids: list[str] = []
        for segment in _MERMAID_ARROW_RE.split(stripped):
            id_match = re.match(r"^\s*([A-Za-z0-9_]+)", segment)
            if id_match is None:
                raise AssertionError(f"Malformed Mermaid edge: {stripped}")
            chain_ids.append(id_match.group(1))
        edges.extend(itertools.pairwise(chain_ids))
    return edges


def _find_cycle(edges: list[tuple[str, str]]) -> list[str] | None:
    adj: dict[str, list[str]] = {}
    nodes: set[str] = set()
    for u, v in edges:
        adj.setdefault(u, []).append(v)
        nodes.add(u)
        nodes.add(v)
    state: dict[str, int] = {}
    trail: list[str] = []

    def dfs(u: str) -> list[str] | None:
        state[u] = 1
        trail.append(u)
        for v in adj.get(u, ()):
            st = state.get(v, 0)
            if st == 1:
                idx = trail.index(v)
                return [*trail[idx:], v]
            if st == 0:
                cyc = dfs(v)
                if cyc is not None:
                    return cyc
        trail.pop()
        state[u] = 2
        return None

    for node in sorted(nodes):
        if state.get(node, 0) == 0:
            found = dfs(node)
            if found is not None:
                return found
    return None


def _iter_own_nodes(
    stmts: list[ast.stmt],
) -> tuple[list[ast.AST], list[ast.FunctionDef | ast.AsyncFunctionDef]]:
    """Collect AST nodes belonging to the enclosing callable without entering nested callable/class bodies."""
    own_nodes: list[ast.AST] = []
    nested_fns: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    stack: list[ast.AST] = []
    for stmt in reversed(stmts):
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            nested_fns.append(stmt)
        elif not isinstance(stmt, (ast.Lambda, ast.ClassDef)):
            stack.append(stmt)
    while stack:
        node = stack.pop()
        own_nodes.append(node)
        for child in reversed(list(ast.iter_child_nodes(node))):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nested_fns.append(child)
            elif not isinstance(child, (ast.Lambda, ast.ClassDef)):
                stack.append(child)
    return own_nodes, list(reversed(nested_fns))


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
        stub_declared: set[str] = set()
        stub_sigs: dict[str, tuple[str, ...]] = {}
        for node in stub_tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                target_name = node.targets[0].id
                if target_name == "__all__" and isinstance(
                    node.value, (ast.List, ast.Tuple)
                ):
                    stub_all = [
                        elt.value
                        for elt in node.value.elts
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    ]
                else:
                    stub_declared.add(target_name)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                stub_declared.add(node.target.id)
            elif isinstance(node, ast.ClassDef):
                stub_declared.add(node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                stub_declared.add(node.name)
                if not _is_overload(node):
                    stub_sigs[node.name] = _param_tokens(node, is_method=False)

        runtime_all = list(getattr(core_mod, "__all__", ()))
        self.assertEqual(
            set(stub_all),
            set(runtime_all),
            "src/ccnv/_core.pyi __all__ drifted from compiled ccnv._core.__all__",
        )
        for name in runtime_all:
            self.assertIn(
                name,
                stub_declared,
                f"Export {name!r} in __all__ has no stub declaration in _core.pyi",
            )
            obj = getattr(core_mod, name)
            if callable(obj):
                self.assertIn(
                    name, stub_sigs, f"Callable {name!r} missing from _core.pyi"
                )
                rt_tokens = _runtime_param_tokens(inspect.signature(obj))
                self.assertTrue(
                    _signatures_match(stub_sigs[name], rt_tokens),
                    f"Signature drift between ccnv._core.{name} {rt_tokens} and src/ccnv/_core.pyi {stub_sigs[name]}",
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
            r"`((?:src|crates|tests)/[A-Za-z0-9_./-]+)`", prose_without_fences
        ):
            self.assertTrue(
                (self.repo_root / cited_path).exists(),
                f"Cited source path in architecture.md does not exist: {cited_path}",
            )

        section_matches = list(re.finditer(r"(?m)^###\s+1\.\d+\s+[^\n]+$", arch_text))
        section_blocks: dict[str, list[str]] = {p: [] for p in _REQUIRED_ARCH_SECTIONS}
        for idx, sec_match in enumerate(section_matches):
            heading = sec_match.group(0)
            end_pos = (
                section_matches[idx + 1].start()
                if idx + 1 < len(section_matches)
                else len(arch_text)
            )
            chunk = arch_text[sec_match.end() : end_pos]
            diagrams = re.findall(
                r"```mermaid\nflowchart\b[^\n]*\n(.*?)```", chunk, flags=re.DOTALL
            )
            for req_prefix in _REQUIRED_ARCH_SECTIONS:
                if heading.startswith(req_prefix):
                    section_blocks[req_prefix].extend(diagrams)

        for req_prefix in _REQUIRED_ARCH_SECTIONS:
            self.assertEqual(
                len(section_blocks[req_prefix]),
                1,
                f"Section {req_prefix!r} in architecture.md must contain exactly 1 Mermaid flowchart",
            )

        mermaid_blocks = [section_blocks[p][0] for p in _REQUIRED_ARCH_SECTIONS]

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
        tier_node_ids: set[str] = set()
        for raw_line in tier_block.splitlines():
            stripped = raw_line.strip()
            sub_match = re.match(r"^subgraph\s+([A-Za-z0-9_]+)", stripped)
            if sub_match is not None:
                tier_node_ids.add(sub_match.group(1))
                continue
            for node_id, label in re.findall(r'([A-Za-z0-9_]+)\["([^"]+)"\]', stripped):
                tier_node_ids.add(node_id)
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

        tier_edges = _extract_mermaid_edges(tier_block)
        for u, v in tier_edges:
            self.assertIn(u, tier_node_ids, f"Tier DAG edge uses undeclared node {u!r}")
            self.assertIn(v, tier_node_ids, f"Tier DAG edge uses undeclared node {v!r}")
        tier_cycle = _find_cycle(tier_edges)
        self.assertIsNone(tier_cycle, f"Tier DAG contains cycle: {tier_cycle}")

        source_paths = sorted(src_root.rglob("*.py")) + [src_root / "_core.pyi"]
        trees: dict[str, tuple[Path, ast.Module]] = {}
        imports_by_mod: dict[str, dict[str, str]] = {}
        all_reexports: dict[str, str] = dict(_LAZY_ROOT_ALIASES)
        top_defs_by_mod: dict[str, set[str]] = {}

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
            trees[mod] = (src_path, tree)
            imp: dict[str, str] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        local_name = alias.asname or alias.name.split(".")[0]
                        imp[local_name] = (
                            alias.name if alias.asname else alias.name.split(".")[0]
                        )
                elif isinstance(node, ast.ImportFrom):
                    base_mod = node.module or ""
                    if node.level > 0:
                        pkg_parts = (
                            mod.split(".")
                            if src_path.name == "__init__.py"
                            else mod.split(".")[:-1]
                        )
                        up = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                        base_mod = ".".join(up + ([base_mod] if base_mod else []))
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        target = f"{base_mod}.{alias.name}" if base_mod else alias.name
                        bound = alias.asname or alias.name
                        imp[bound] = target
                        all_reexports[f"{mod}.{bound}"] = target
            imports_by_mod[mod] = imp
            top_defs_by_mod[mod] = {
                n.name
                for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }

        def canonical(sym: str) -> str:
            seen: set[str] = set()
            cur = _LAZY_ROOT_ALIASES.get(sym, sym)
            while cur in all_reexports and cur not in seen:
                seen.add(cur)
                cur = all_reexports[cur]
            return _LAZY_ROOT_ALIASES.get(cur, cur)

        class_fields: dict[str, dict[str, str]] = {}
        return_types: dict[str, str] = {}

        def resolve_chain(
            expr: ast.AST,
            mod: str,
            local_env: dict[str, str],
            enclosing_cls: str | None,
        ) -> str | None:
            if isinstance(expr, ast.Name):
                if expr.id in local_env:
                    return canonical(local_env[expr.id])
                if expr.id in {"self", "cls"} and enclosing_cls is not None:
                    return enclosing_cls
                if expr.id in top_defs_by_mod.get(mod, ()):
                    return f"{mod}.{expr.id}"
                if expr.id in imports_by_mod.get(mod, {}):
                    return canonical(imports_by_mod[mod][expr.id])
                return _LAZY_ROOT_ALIASES.get(expr.id)
            if isinstance(expr, ast.Attribute):
                recv = resolve_chain(expr.value, mod, local_env, enclosing_cls)
                if recv is None and isinstance(expr.value, ast.Call):
                    callee = resolve_chain(
                        expr.value.func, mod, local_env, enclosing_cls
                    )
                    if callee in class_fields:
                        recv = callee
                    elif callee is not None and callee in return_types:
                        recv = return_types[callee]
                if recv is None:
                    return None
                if recv in class_fields and expr.attr in class_fields[recv]:
                    return class_fields[recv][expr.attr]
                return canonical(f"{recv}.{expr.attr}")
            return None

        def resolve_type_expr(expr: ast.AST | None, mod: str) -> str | None:
            if expr is None:
                return None
            if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
                return resolve_type_expr(expr.left, mod) or resolve_type_expr(
                    expr.right, mod
                )
            return resolve_chain(expr, mod, {}, None)

        for mod, (_, tree) in trees.items():
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    rt = resolve_type_expr(node.returns, mod)
                    if rt is not None:
                        return_types[f"{mod}.{node.name}"] = rt
                elif isinstance(node, ast.ClassDef):
                    cqual = f"{mod}.{node.name}"
                    fmap: dict[str, str] = {}
                    for member in node.body:
                        if isinstance(member, ast.AnnAssign) and isinstance(
                            member.target, ast.Name
                        ):
                            ft = resolve_type_expr(member.annotation, mod)
                            if ft is not None:
                                fmap[member.target.id] = ft
                        elif isinstance(
                            member, (ast.FunctionDef, ast.AsyncFunctionDef)
                        ):
                            rt = resolve_type_expr(member.returns, mod)
                            if rt is not None:
                                return_types[f"{cqual}.{member.name}"] = rt
                    class_fields[cqual] = fmap

        calls_by_qual: dict[str, set[str]] = {}
        short_to_quals: dict[str, set[str]] = {}

        def register_fn(
            fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
            qual: str,
            mod: str,
            enclosing_cls: str | None,
            outer_env: dict[str, str],
        ) -> None:
            local_env = dict(outer_env)
            for arg in (
                *fn_node.args.posonlyargs,
                *fn_node.args.args,
                *fn_node.args.kwonlyargs,
            ):
                pt = resolve_type_expr(arg.annotation, mod)
                if pt is not None:
                    local_env[arg.arg] = pt
            own_nodes, nested_fns = _iter_own_nodes(fn_node.body)
            for nfn in nested_fns:
                local_env[nfn.name] = f"{qual}.<locals>.{nfn.name}"
            for sub in own_nodes:
                if (
                    isinstance(sub, ast.Assign)
                    and len(sub.targets) == 1
                    and isinstance(sub.targets[0], ast.Name)
                    and isinstance(sub.value, ast.Call)
                ):
                    callee = resolve_chain(
                        sub.value.func, mod, local_env, enclosing_cls
                    )
                    if callee is not None and callee in return_types:
                        local_env[sub.targets[0].id] = return_types[callee]
                    elif callee is not None and callee in class_fields:
                        local_env[sub.targets[0].id] = callee
                elif isinstance(sub, ast.AnnAssign) and isinstance(
                    sub.target, ast.Name
                ):
                    at = resolve_type_expr(sub.annotation, mod)
                    if at is not None:
                        local_env[sub.target.id] = at

            called: set[str] = set()
            for sub in own_nodes:
                if isinstance(sub, ast.Call):
                    target = resolve_chain(sub.func, mod, local_env, enclosing_cls)
                    if target is not None:
                        called.add(target)
            calls_by_qual[qual] = called
            for nfn in nested_fns:
                nqual = f"{qual}.<locals>.{nfn.name}"
                short_to_quals.setdefault(nqual, set()).add(nqual)
                register_fn(nfn, nqual, mod, enclosing_cls, local_env)

        for mod, (src_path, tree) in trees.items():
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
                    register_fn(node, qual, mod, None, {})
                elif isinstance(node, ast.ClassDef):
                    cqual = f"{mod}.{node.name}"
                    for member in node.body:
                        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            qual = f"{cqual}.{member.name}"
                            for key in (
                                member.name,
                                f"{node.name}.{member.name}",
                                qual,
                                qual.removeprefix("ccnv."),
                            ):
                                short_to_quals.setdefault(key, set()).add(qual)
                            register_fn(member, qual, mod, cqual, {})

        def is_reachable(src_label: str, dst_label: str) -> bool:
            srcs: set[str] = set()
            for part in (p.strip() for p in src_label.split("/")):
                srcs.update(short_to_quals.get(part, set()))
            dsts: set[str] = set()
            for part in (p.strip() for p in dst_label.split("/")):
                dsts.update(short_to_quals.get(part, set()))
            if not srcs or not dsts:
                return False
            visited: set[str] = set()
            stack = list(srcs)
            while stack:
                current = stack.pop()
                for callee_tok in calls_by_qual.get(current, ()):
                    cands = short_to_quals.get(
                        callee_tok,
                        {callee_tok} if callee_tok in calls_by_qual else set(),
                    )
                    for next_qual in cands:
                        if next_qual in dsts:
                            return True
                        if next_qual not in visited:
                            visited.add(next_qual)
                            stack.append(next_qual)
            return False

        for dag_idx, dag_block in enumerate(mermaid_blocks[1:], start=2):
            node_labels: dict[str, str] = {}
            subgraph_ids: set[str] = set()
            for raw_line in dag_block.splitlines():
                stripped = raw_line.strip()
                sub_match = re.match(r"^subgraph\s+([A-Za-z0-9_]+)", stripped)
                if sub_match is not None:
                    subgraph_ids.add(sub_match.group(1))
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

            all_dag_edges = _extract_mermaid_edges(dag_block)
            for u, v in all_dag_edges:
                self.assertTrue(
                    u in node_labels or u in subgraph_ids,
                    f"DAG 1.{dag_idx} edge uses undeclared node {u!r}",
                )
                self.assertTrue(
                    v in node_labels or v in subgraph_ids,
                    f"DAG 1.{dag_idx} edge uses undeclared node {v!r}",
                )
            dag_cycle = _find_cycle(all_dag_edges)
            self.assertIsNone(
                dag_cycle, f"DAG 1.{dag_idx} contains a directed cycle: {dag_cycle}"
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
