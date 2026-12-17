# CHANGELOG

<!-- version list -->

## Unreleased

### Breaking Changes

- **synthesizer**: Move the AdvGAN synthesizer (`method: AdvGAN`) and the LLM
  text synthesizer (`custom_method` with class `LLM_synthesizer`) to the `initial-methods` branch
  (tag `initial-methods-v1`), kept for research comparison and for reproducing results produced
  with them; their synthetic output does not carry a differential privacy guarantee covering the
  whole flow. Use `method: DPflow_AdvGAN` and the DP LLM text synthesizer (`DP_LLM_synthesizer`,
  dp-llm-synth). A configuration that still names them stops with an error that names the branch
  and the replacement.

### Bug Fixes

- **deps**: Upgrade opentelemetry-api to 1.45.2 and tornado to 6.6.1 (Python 3.11); assess
  CVE-2026-126347, CVE-2026-126191 and CVE-2026-126193 in `.trivyignore.yaml`

- **synthesizer**: The DP LLM text synthesizer checks every `lmstudio` server and model
  (`check_server`, default `true`) before anything is computed from the data, and stops with an
  error instead of returning an empty table when no valid row is generated

- **utils**: A `custom_method` module that is not found now raises `UnableToLoadError` (with the
  replacement hint for a module moved to the `initial-methods` branch) also when the tests run through a console-script
  launcher such as `pytest.exe` or when an unrelated `.py` file is on `sys.path`: a non-directory
  `sys.path` entry is a candidate only when it is a `.py` file with the file name of `module_path`

- **synthesizer**: `DPflow_AdvGAN` without `sample_num_rows` generates as many rows as the
  training data, as `DPflow_Copula` does, and decides the row count before any budget is spent;
  through the Synthesizer front end or Executor it used to train, write the privacy report and then
  fail at sampling, and direct use of `DPflowAdvGANSynthesizer` generated 100 rows

- **synthesizer**: `DPflow_Copula` rejects a negative `sample_num_rows` with `ConfigError` when it
  is created and before any budget is spent, with the same rule as `DPflow_AdvGAN`; it used to
  release the marginals and the copula and write the privacy report before failing at sampling
  (direct use), or to generate as many rows as the training data (through the Synthesizer front end
  or Executor)

- **synthesizer**: A `method:` set to a name of the LLM text synthesizer (`llm-synth`, the
  experiment name of its examples, or `LLM_synthesizer`, its class) now gets an error that names the
  DP LLM synthesizer (`custom_method` with `DP_LLM_synthesizer.py`); these names were never valid
  methods and used to get the plain unsupported-method error. The DP LLM synthesizer no longer
  leaves an empty `log_folder` behind when its server check fails

- **evaluator**: Anonymeter SinglingOut maps column names that pandas queries cannot use (for
  example `marital-status`) to query-safe names before the evaluation and writes the original names
  back into the reported queries; such names used to make the queries fail. Data whose column names
  are all safe give the same result as before. Non-string column names (for example `0`), which
  `DataFrame.query` cannot refer to, keep their query-safe names in the reported queries

- **evaluator**: Anonymeter SinglingOut with `mode: univariate` runs instead of stopping with
  `TypeError` (`n_cols` is not used in that mode)

- **synthesizer**: The built-in Gaussian Copula (`petsard-gaussian_copula`, the default method)
  keeps the correlations between the other columns when some columns are constant, instead of
  using the identity matrix for the whole correlation matrix, and no longer prints numpy's
  `RuntimeWarning: invalid value encountered in subtract` for them; `DPflow_Copula` and
  `DPflow_AdvGAN` are not affected

- **docker**: Assess in `.trivyignore.yaml` the setuptools 70.3.0 entry of pip's SBOM
  (CVE-2025-47273, CVE-2026-59890, GHSA-xmj3-9gf7-h52w) that image scans report; pip 26.3
  vendors only `pkg_resources` from it, and the installed setuptools is 84.2.1

### Documentation

- Move the guides, demo configurations, notebooks and tutorial examples of the AdvGAN synthesizer and
  the LLM text synthesizer to the `initial-methods` branch. `tutorial/README.md` and the
  documentation site note the branch and the privacy limits of these two synthesizers, and their
  former pages on the documentation site now explain the move and point to the differentially
  private synthesizers

- `tutorial/run_json1.py` runs DP AdvGAN (`DPflow_AdvGAN`) on JSON records with JSON
  output, and `tutorial/run_llm1.py` runs dp-llm-synth (the same script as `run_dp3_llm.py`), so
  the commands of the course recording stay the same; `tutorial/README.md` maps the course units
  and the examples of the recording to these files

- Define the working directory in the documentation site (Getting Started, Extended Features Setup,
  the missing-data tutorial and the Glossary)

- Recommend Python 3.11.5 or later, install the text example with the `llm` extra, and describe
  the installation from the source root in `README.md`

- Run the tests with `python -m pytest` from the installation from source, and set `PYTHONUTF8=1`
  on Windows so that YAML and schema files with non-ASCII text load as UTF-8 (`README.md`); the DP
  synthesizer pages state the new `DPflow_AdvGAN` default for `sample_num_rows` and that it is a
  positive integer


## v1.10.2-rc.5 (2026-07-10)

### Chores

- **ci.deps**: Bump the actions-dependencies group with 4 updates
  ([#1022](https://github.com/nics-dp/petsard/pull/1022),
  [`391db57`](https://github.com/nics-dp/petsard/commit/391db57acc7eba9d7a17df3317081f078bde777d))


## v1.10.2-rc.4 (2026-07-10)

### Bug Fixes

- **deps**: Bump soupsieve to 2.8.4 to fix CVE-2026-49476/49477
  ([#1023](https://github.com/nics-dp/petsard/pull/1023),
  [`06109dd`](https://github.com/nics-dp/petsard/commit/06109dd14f0576ffcd4b1c2eb62538bbbe56915d))


## v1.10.2-rc.3 (2026-07-03)

### Chores

- **ci.deps**: Bump the actions-dependencies group with 7 updates
  ([#1021](https://github.com/nics-dp/petsard/pull/1021),
  [`0394132`](https://github.com/nics-dp/petsard/commit/039413285ed59f6aa944ae821c9dfa2b8d80ca69))


## v1.10.2-rc.2 (2026-06-26)

### Chores

- **ci.deps**: Bump actions/cache from 5.0.5 to 6.0.0
  ([#1019](https://github.com/nics-dp/petsard/pull/1019),
  [`6b348ee`](https://github.com/nics-dp/petsard/commit/6b348ee7a4110dd26c6a8cd6bc28f308c33e9ff9))

- **ci.deps**: Bump the actions-dependencies group with 2 updates
  ([#1018](https://github.com/nics-dp/petsard/pull/1018),
  [`adca6e0`](https://github.com/nics-dp/petsard/commit/adca6e0858c79b9b41e52508e446af763e45a2c2))


## v1.10.2-rc.1 (2026-06-13)

### Bug Fixes

- **ci**: Address copilot review on release workflow
  ([#1000](https://github.com/nics-dp/petsard/pull/1000),
  [`3d5a843`](https://github.com/nics-dp/petsard/commit/3d5a843775a17512c916cf9ed8983e8d92b5129d))

- **ci**: Pin trivy-action to existing v0.36.0 tag
  ([#989](https://github.com/nics-dp/petsard/pull/989),
  [`8b789f2`](https://github.com/nics-dp/petsard/commit/8b789f2f270e4ef5275b6de7864466ca593799fb))

- **ci**: Pin trivy-action to existing v0.36.0 tag
  ([#986](https://github.com/nics-dp/petsard/pull/986),
  [`6fea281`](https://github.com/nics-dp/petsard/commit/6fea281bab6c28deaa82bdb0906b5d8984c7a66d))

- **ci**: Serialize releases and skip self-triggered version commit
  ([#1000](https://github.com/nics-dp/petsard/pull/1000),
  [`3d5a843`](https://github.com/nics-dp/petsard/commit/3d5a843775a17512c916cf9ed8983e8d92b5129d))

- **ci**: Use github app token for semantic-release push
  ([#1000](https://github.com/nics-dp/petsard/pull/1000),
  [`3d5a843`](https://github.com/nics-dp/petsard/commit/3d5a843775a17512c916cf9ed8983e8d92b5129d))

- **deps**: Bump 12 vulnerable dependencies to patched versions
  ([#989](https://github.com/nics-dp/petsard/pull/989),
  [`8b789f2`](https://github.com/nics-dp/petsard/commit/8b789f2f270e4ef5275b6de7864466ca593799fb))

- **deps**: Bump 12 vulnerable dependencies to patched versions
  ([#986](https://github.com/nics-dp/petsard/pull/986),
  [`6fea281`](https://github.com/nics-dp/petsard/commit/6fea281bab6c28deaa82bdb0906b5d8984c7a66d))

- **deps**: Bump gitpython and pip to patched versions
  ([#989](https://github.com/nics-dp/petsard/pull/989),
  [`8b789f2`](https://github.com/nics-dp/petsard/commit/8b789f2f270e4ef5275b6de7864466ca593799fb))

- **deps**: Patch remaining gitpython and pip CVEs
  ([#989](https://github.com/nics-dp/petsard/pull/989),
  [`8b789f2`](https://github.com/nics-dp/petsard/commit/8b789f2f270e4ef5275b6de7864466ca593799fb))

- **deps,ci**: Patch 25 CVEs, repair + harden vulnerability-scan CI
  ([#989](https://github.com/nics-dp/petsard/pull/989),
  [`8b789f2`](https://github.com/nics-dp/petsard/commit/8b789f2f270e4ef5275b6de7864466ca593799fb))

- **deps,ci**: Patch 25 CVEs, repair + harden vulnerability-scan CI
  ([#986](https://github.com/nics-dp/petsard/pull/986),
  [`6fea281`](https://github.com/nics-dp/petsard/commit/6fea281bab6c28deaa82bdb0906b5d8984c7a66d))

### Chores

- Integrate dev into main — CI security hardening & dependency CVE patches
  ([#986](https://github.com/nics-dp/petsard/pull/986),
  [`6fea281`](https://github.com/nics-dp/petsard/commit/6fea281bab6c28deaa82bdb0906b5d8984c7a66d))

- **ci**: Pin all actions to commit SHA and add least-privilege permissions
  ([#989](https://github.com/nics-dp/petsard/pull/989),
  [`8b789f2`](https://github.com/nics-dp/petsard/commit/8b789f2f270e4ef5275b6de7864466ca593799fb))

- **ci**: Pin all actions to commit SHA and add least-privilege permissions
  ([#986](https://github.com/nics-dp/petsard/pull/986),
  [`6fea281`](https://github.com/nics-dp/petsard/commit/6fea281bab6c28deaa82bdb0906b5d8984c7a66d))

- **ci.deps**: Bump actions/cache from 4 to 5 ([#989](https://github.com/nics-dp/petsard/pull/989),
  [`8b789f2`](https://github.com/nics-dp/petsard/commit/8b789f2f270e4ef5275b6de7864466ca593799fb))

- **ci.deps**: Bump actions/cache from 4 to 5 ([#986](https://github.com/nics-dp/petsard/pull/986),
  [`6fea281`](https://github.com/nics-dp/petsard/commit/6fea281bab6c28deaa82bdb0906b5d8984c7a66d))

- **ci.deps**: Bump actions/checkout from 5 to 6
  ([#989](https://github.com/nics-dp/petsard/pull/989),
  [`8b789f2`](https://github.com/nics-dp/petsard/commit/8b789f2f270e4ef5275b6de7864466ca593799fb))

- **ci.deps**: Bump actions/checkout from 5 to 6
  ([#986](https://github.com/nics-dp/petsard/pull/986),
  [`6fea281`](https://github.com/nics-dp/petsard/commit/6fea281bab6c28deaa82bdb0906b5d8984c7a66d))

- **ci.deps**: Bump actions/upload-artifact from 5 to 6
  ([#989](https://github.com/nics-dp/petsard/pull/989),
  [`8b789f2`](https://github.com/nics-dp/petsard/commit/8b789f2f270e4ef5275b6de7864466ca593799fb))

- **ci.deps**: Bump actions/upload-artifact from 5 to 6
  ([#986](https://github.com/nics-dp/petsard/pull/986),
  [`6fea281`](https://github.com/nics-dp/petsard/commit/6fea281bab6c28deaa82bdb0906b5d8984c7a66d))

- **ci.deps**: Bump the actions-dependencies group across 1 directory with 3 updates
  ([#989](https://github.com/nics-dp/petsard/pull/989),
  [`8b789f2`](https://github.com/nics-dp/petsard/commit/8b789f2f270e4ef5275b6de7864466ca593799fb))

- **ci.deps**: Bump the actions-dependencies group across 1 directory with 3 updates
  ([#986](https://github.com/nics-dp/petsard/pull/986),
  [`6fea281`](https://github.com/nics-dp/petsard/commit/6fea281bab6c28deaa82bdb0906b5d8984c7a66d))

- **deps**: Bump aquasecurity/trivy-action ([#989](https://github.com/nics-dp/petsard/pull/989),
  [`8b789f2`](https://github.com/nics-dp/petsard/commit/8b789f2f270e4ef5275b6de7864466ca593799fb))

- **deps**: Bump aquasecurity/trivy-action ([#986](https://github.com/nics-dp/petsard/pull/986),
  [`6fea281`](https://github.com/nics-dp/petsard/commit/6fea281bab6c28deaa82bdb0906b5d8984c7a66d))

- **deps**: Bump aquasecurity/trivy-action from 0.33.1 to 0.34.0 in /.github/workflows in the
  github_actions group across 1 directory ([#989](https://github.com/nics-dp/petsard/pull/989),
  [`8b789f2`](https://github.com/nics-dp/petsard/commit/8b789f2f270e4ef5275b6de7864466ca593799fb))

- **deps**: Bump aquasecurity/trivy-action from 0.33.1 to 0.34.0 in /.github/workflows in the
  github_actions group across 1 directory ([#986](https://github.com/nics-dp/petsard/pull/986),
  [`6fea281`](https://github.com/nics-dp/petsard/commit/6fea281bab6c28deaa82bdb0906b5d8984c7a66d))

- **github**: Add CODEOWNERS ([#989](https://github.com/nics-dp/petsard/pull/989),
  [`8b789f2`](https://github.com/nics-dp/petsard/commit/8b789f2f270e4ef5275b6de7864466ca593799fb))

- **github**: Add CODEOWNERS ([#986](https://github.com/nics-dp/petsard/pull/986),
  [`6fea281`](https://github.com/nics-dp/petsard/commit/6fea281bab6c28deaa82bdb0906b5d8984c7a66d))


## v1.10.1 (2025-11-20)

- No changes since v1.10.1-rc.6.
## v1.10.1-rc.6 (2025-11-20)


## v1.10.1-rc.5 (2025-11-20)


## v1.10.1-rc.4 (2025-11-20)


## v1.10.1-rc.3 (2025-11-20)


## v1.10.1-rc.2 (2025-11-20)

### Bug Fixes

- **demo**: Resolve Colab execution errors and update docs
  ([`319aedc`](https://github.com/nics-dp/petsard/commit/319aedc7a549a4c12465f40035799c17265ad4a5))


## v1.10.1-rc.1 (2025-11-20)


## v1.10.0-rc.5 (2025-11-20)

### Bug Fixes

- **ci**: Allow cleanup step to fail if package doesn't exist
  ([`012f4f5`](https://github.com/nics-dp/petsard/commit/012f4f57d37e00942eedf06c7ff25d10b6694851))


## v1.10.0-rc.4 (2025-11-20)

### Bug Fixes

- Correct repository check in image-publish workflow
  ([`5a97897`](https://github.com/nics-dp/petsard/commit/5a97897a045f5746d5a0c6fc49b3fc43261d9042))

- Correct repository URLs in pyproject.toml
  ([`d4a0a33`](https://github.com/nics-dp/petsard/commit/d4a0a33c414ef1557ed94421171e1c67db1fe7d7))

- **ci**: Always build and publish packages on branch push
  ([`a2dfe50`](https://github.com/nics-dp/petsard/commit/a2dfe5023c37395b7943190d3affda2532a005e5))


## v1.10.0-rc.3 (2025-11-20)

### Bug Fixes

- **ci**: Correct Python syntax in test report generation
  ([`de583e0`](https://github.com/nics-dp/petsard/commit/de583e064935d764b1c828b06afe501703d0821b))

- **logging**: Replace print statements with logger in error handling
  ([`a829bd1`](https://github.com/nics-dp/petsard/commit/a829bd1143b445aa1b869839af4cf8253865a70b))

### Chores

- **release**: Remove changelog generation
  ([`2c8ddb3`](https://github.com/nics-dp/petsard/commit/2c8ddb3ca9ff0d578d835b035ec69685c191d743))

### Code Style

- **lint**: Apply ruff safe auto-fixes
  ([`d4a36f7`](https://github.com/nics-dp/petsard/commit/d4a36f7cf041b567a0e231db5165afd1daafba03))

### Documentation

- **dev-guide**: Add navigation links to subpages
  ([`193fd5e`](https://github.com/nics-dp/petsard/commit/193fd5e051a12d0e880d6a82f5c0455fd7313a66))

- **error-handling**: Rewrite error handling guide with error-code-first approach
  ([`2cba269`](https://github.com/nics-dp/petsard/commit/2cba2695a812187f14e152fee65c3baf47e4669e))

- **i18n**: Translate Chinese comments to English
  ([`7f0fe26`](https://github.com/nics-dp/petsard/commit/7f0fe26eb64bf17f973220fa819f167faeeb98c5))

### Refactoring

- **exceptions**: Establish hierarchical exception architecture with error codes
  ([`645bd96`](https://github.com/nics-dp/petsard/commit/645bd968be4b3f1b990c404012035cce6f060c0b))

- **logging**: Optimize log levels, formatting, and timing records
  ([`6ef1830`](https://github.com/nics-dp/petsard/commit/6ef1830f3bcbae7b90db64275f581f84246b013a))

- **synthesizer**: Remove SDV dependency
  ([`adbb407`](https://github.com/nics-dp/petsard/commit/adbb40732cac8e67b0a5efa276137f7e45444440))


## v1.10.0-rc.2 (2025-11-19)

### Documentation

- **adapter-api**: Complete API reference documentation
  ([`8111da7`](https://github.com/nics-dp/petsard/commit/8111da738a5423ae35b26e11106728b554d05f1a))

- **api**: Refactor internal API docs and consolidate YAML guides
  ([`02f5089`](https://github.com/nics-dp/petsard/commit/02f50890d5585cb51c177abdc4774c8121004ac3))

- **developer-guide**: Remove deprecated guides and simplify structure
  ([`e18b8ff`](https://github.com/nics-dp/petsard/commit/e18b8ff760c8f83250db18b5d08c60082b3b24ad))

### Refactoring

- **adapter**: Consolidate common patterns and add type annotations
  ([`3fe1c04`](https://github.com/nics-dp/petsard/commit/3fe1c043eab10531f38a952acd31d80f625f394d))

- **core**: Remove eval() usage and improve code quality
  ([`8c33292`](https://github.com/nics-dp/petsard/commit/8c33292551e825db1d58257bbcaf8194ab3de19e))

- **deps**: Optimize dependency groups and update install docs
  ([`2a68acb`](https://github.com/nics-dp/petsard/commit/2a68acb142e49e9419987fe7c1814bd490755109))

### Testing

- Achieve 100% pass rate and streamline docs
  ([`056afe5`](https://github.com/nics-dp/petsard/commit/056afe52c560478c6cb425ee3bfd90c1079f8c6a))


## v1.10.0-rc.1 (2025-11-19)


## v1.9.0 (2025-10-19)


## v1.8.1 (2025-10-18)

- Initial Release
