# Repository Guidance

## Scope and priorities

Write direct, readable, team-oriented Python. Prefer domain language and visible data flow over cleverness, speculative generality, or abstraction for its own sake.

Resolve conflicts in this order:

1. Follow the user's explicit scope and requested behavior.
2. Preserve correctness, security, public interfaces, data schemas, tested behavior, and scientific conventions.
3. Follow repository configuration and enforced formatter, linter, and type-checker output.
4. Apply the coding preferences below.
5. Minimize unrelated diff churn.

Treat cleanup and refactoring as behavior-preserving unless the user explicitly requests a behavior change. Observable behavior includes exceptions, import side effects, CLI output, serialization, random-number use, dtype, device, tensor shape, and documented performance guarantees. Do not silently fix unrelated bugs discovered during cleanup.

The primary first-party package is `minimum_esmfold2`. Treat `esm` as external/submodule code and do not edit it unless the task explicitly includes it. Exclude generated, vendored, migration, build, and external code from broad cleanup requests unless explicitly included.

## Establish behavior before editing

- Read the relevant code, tests, `pyproject.toml`, and repository instructions before editing.
- Identify the smallest existing test set that exercises the target.
- Use the repository-native Python environment and test command. This project requires Python 3.10 or newer and uses `pytest` with tests under `tests`.
- Run focused tests before behavior-affecting structural edits and run the same tests afterward. Record pre-existing failures and compare like with like.
- For mechanical import, comment, annotation, or formatting changes, use proportional checks such as compilation, the configured formatter/linter/type checker, or focused tests.
- Do not weaken tests to make a refactor pass. Do not trigger downloads, CUDA, large datasets, remote machines, or slow integration suites unless requested.
- After editing, review the diff for accidental behavior changes, stale imports or comments, unnecessary file movement, and unrelated churn.

## Imports and module layout

- Keep the module docstring first and `from __future__ import ...` statements immediately after it.
- Group imports in this order: all direct `import ...` statements, then all ordinary `from ... import ...` statements. Within each group, place standard-library imports before third-party imports. Put repository-local imports in a distinct final section.
- Preserve guarded, optional, registration, and initialization-sensitive import order. Treat those as ordering barriers.
- Leave two blank lines after the complete import block before module configuration or the first definition.
- Keep descriptive all-caps configuration near the top of runnable modules.
- Do not fight an enforced formatter. Keep its output unless the task explicitly includes changing formatter configuration.

## Functions, types, and control flow

- Give each function one narrow, typed responsibility. Use precise parameter and return types, concrete domain types, and parameterized containers. Use `Any` only at a genuinely dynamic boundary.
- Respect Python 3.10, project typing conventions, runtime annotation behavior, framework-discovered fields, serialization schemas, and import-cycle constraints.
- Prefer straightforward control flow for supported, well-typed inputs. Do not add speculative compatibility paths, silent fallback cascades, or defensive branches without a real requirement.
- Raise ordinary exceptions for invalid external input. Use assertions for internal invariants and programmer assumptions. Do not add quota-driven assertions.
- Avoid broad `except Exception` handlers unless the boundary genuinely requires them and preserves useful failure context.
- Separate guards, loops, exception handling, and distinct logical phases with blank lines when that improves scanning.
- Keep parser declarations on one line when comfortably readable.
- Do not introduce wrappers that merely rename one call. Extract a one-use helper only when it names a real domain concept, isolates a separately testable phase, or materially clarifies the caller.

## Names, comments, and documentation

- Use domain-specific names. Avoid vague names such as `data`, `result`, `info`, or `manager` when a protein, feature, residue, structure, mask, embedding, or model-specific name is available.
- Comment intent, assumptions, units, biological conventions, non-obvious mechanics, and design rationale.
- Remove comments and docstrings that merely narrate syntax or repeat a precise name and type. Keep useful comments close to the code they qualify.
- Verify that an API is actually deprecated before replacing it.
- Preserve meaningful safeguards, make their scope explicit, and keep their implementation proportional.

## Numerical Python and tensor shapes

Apply these rules to NumPy, PyTorch, JAX, and similar array code:

- Maintain a complete, accurate shape trace for every tensor-valued binding or transformation in edited numerical code. Cover inputs, creation, assignment, reassignment, in-place mutation, layer calls, reshape, transpose, indexing, slicing, masking, reductions, concatenation, stacking, broadcasting, and returned tensors.
- Put shape comments on the expression line when practical. Annotate the final binding once rather than every subexpression in a chained right-hand side. Include unchanged shapes after layer calls so the trace stays continuous. Use `()` for scalar arrays or tensors.
- Use lowercase dimension symbols: `b` for batch, `l` for sequence length, `d` for hidden width, `h` for attention heads, `c` for classes, and `n` for a generic count. Define nonstandard symbols near first use; use compound symbols such as `d_h` when needed.
- Comment scalar dimension definitions that recur in later shapes, for example `self.hidden_size = config.hidden_size  # d`.
- Derive shapes from contracts, configuration, tests, and upstream operations. Never invent a plausible shape. Represent dynamic or unprovable dimensions honestly with a defined symbol or ellipsis.
- Treat stale shape comments as correctness defects and update them with the code.
- Use uppercase single-letter names for mathematical matrices and tensors such as `X`, `Q`, `K`, `V`, and `W_q`, with `W` reserved for weights. Keep descriptive tensor names lowercase, such as `hidden_states`, `attention_mask`, and `logits`. Preserve established domain notation and do not replace a clear descriptive name with a single letter merely for style.

## Cohesive structure

- Give each module one primary responsibility. Split by ownership and dependency direction, not arbitrary line count.
- Keep reusable helpers near the feature that owns them. Do not create catch-all `utils.py` modules or add unrelated helpers to an existing one.
- Give extracted modules a small, intentional public surface. Avoid circular imports and implicit shared state.
- Use a class when state and behavior form a meaningful domain object or workflow. Prefer a function, typed value, or dataclass for simple transformations and records.
- Keep entry points thin: parse arguments, construct configuration and collaborators, then invoke a short visible workflow. Prefer named steps such as `load`, `validate`, `step`, and `save` over dense orchestration or framework-like indirection.

## Completion standard

For implementation or refactoring work, report the scope inspected, files changed, what became clearer, the baseline and final verification commands and outcomes, and any pre-existing failures or unverified behavior. State any narrow exception where correctness, tests, repository constraints, or the user's request required retaining complexity.

Maintain agent instructions only in AGENTS.md. Treat AGENTS.md as the canonical, cumulative source of repository guidance; do not create or expand separate CLAUDE.md guidance. Preserve existing information when updating this file.
