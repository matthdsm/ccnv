# `ccnv` Galaxy ToolShed Suite

This directory packages the five `ccnv` Galaxy tool wrappers (`ccnv_extract`, `ccnv_ref_gc`, `ccnv_reference`, `ccnv_ref_qc`, and `ccnv_predict`) together with the `suite_ccnv` repository suite definition for both the **Test Galaxy ToolShed** (`https://testtoolshed.g2.bx.psu.edu/`) and the **Main Galaxy ToolShed** (`https://toolshed.g2.bx.psu.edu/`).

## Directory Layout

- `.shed.yml`: Planemo multi-repository configuration (`auto_tool_repositories` + `suite_ccnv`).
- `macros.xml`: Shared `@TOOL_VERSION@`, Bioconda/container `<requirements>`, FASTA/covariate staging macros, and citations.
- `ccnv_extract.xml`, `ccnv_ref_gc.xml`, `ccnv_reference.xml`, `ccnv_ref_qc.xml`, `ccnv_predict.xml`: Galaxy `24.1` tool wrappers.
- `repository_dependencies.xml`: XSD-validated suite dependency manifest (ToolShed URL and `changeset_revision` are omitted so each targeted ToolShed populates its own local revisions upon upload; excluded from individual tool tarballs via `.shed.yml`).
- `README.rst`: reStructuredText README rendered on Galaxy ToolShed repository pages.
- `tool_data_table_conf.xml.sample` & `tool-data/all_fasta.loc.sample`: Sample `all_fasta` data-table registration for cached reference genomes.
- `tool_data_table_conf.xml.test` & `test-data/`: Minimal synthetic fixtures (`sample.bam`, `genome.fa`, `sample.ccnv`, `reference.ccnv`, `all_fasta.loc`) used by `planemo test` and automated ToolShed installation tests.

> [!NOTE]
> Legacy `tool_dependencies.xml` is intentionally absent: Galaxy resolves `ccnv` via Bioconda (`<requirement type="package" version="@TOOL_VERSION@">ccnv</requirement>`) and BioContainers/GHCR (`ghcr.io/matthdsm/ccnv:@TOOL_VERSION@`).

## Linting & Testing with Planemo (`galaxy` Pixi Environment)

```console
# 1. Lint ToolShed metadata, README.rst, XSD schemas, DOIs, URLs, and all 5 tool XMLs
pixi run -e galaxy planemo shed_lint --tools --ensure_metadata --urls --doi -s EDAMTermsValid,shed_remote_repository_url galaxy/

# 2. Build local ToolShed upload tarballs for inspection (writes shed_upload_*.tar.gz)
pixi run -e galaxy planemo shed_upload --tar_only --shed_target testtoolshed galaxy/

# 3. Run functional tool tests via Planemo
pixi run -e galaxy planemo test --conda_channels conda-forge,bioconda galaxy/
```

## Publishing to Test ToolShed and Main ToolShed

Configure your API keys in `~/.planemo.yml` (or pass `--shed_key` / `--shed_key_from_env`):

```yaml
sheds:
  testtoolshed:
    key: "<TEST_TOOLSHED_API_KEY>"
  toolshed:
    key: "<MAIN_TOOLSHED_API_KEY>"
```

### 1. Upload to Test Galaxy ToolShed (`testtoolshed`)

```console
# First-time repository creation + initial tarball & metadata upload (all 5 tools + suite_ccnv):
pixi run -e galaxy planemo shed_create --shed_target testtoolshed galaxy/

# Subsequent updates (creates missing repos if --force_repository_creation is set, skips unchanged revisions):
pixi run -e galaxy planemo shed_update --shed_target testtoolshed --check_diff --force_repository_creation galaxy/

# Inspect diff between local working directory and Test ToolShed:
pixi run -e galaxy planemo shed_diff --shed_target testtoolshed galaxy/
```

### 2. Upload to Main Galaxy ToolShed (`toolshed`)

Ensure `ccnv` `@TOOL_VERSION@` in `macros.xml` matches the version published on Bioconda (`pixi run bump-version <X.Y.Z>` synchronizes `@TOOL_VERSION@` automatically):

```console
# First-time repository creation + initial tarball & metadata upload on Main ToolShed:
pixi run -e galaxy planemo shed_create --shed_target toolshed galaxy/

# Subsequent release updates on Main ToolShed:
pixi run -e galaxy planemo shed_update --shed_target toolshed --check_diff --force_repository_creation galaxy/

# Inspect diff between local working directory and Main ToolShed:
pixi run -e galaxy planemo shed_diff --shed_target toolshed galaxy/
```
