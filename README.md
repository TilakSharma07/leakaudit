# leakaudit

[![ci](https://github.com/TilakSharma07/leakaudit/actions/workflows/ci.yml/badge.svg)](https://github.com/TilakSharma07/leakaudit/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24609918.svg)](https://doi.org/10.5281/zenodo.24609918)

Find data leakage and reproducibility defects in machine-learning code, scripts and
Jupyter notebooks — before a reviewer, a collaborator or a regulator finds them.

```
$ leakaudit analysis/
[HIGH] LK001  model.py:12
         StandardScaler.fit_transform() runs on line 12, before the split on line 17
         -> Statistics from the held-out rows reach the training data. Fit the
            transformer on the training split only, or wrap it in a Pipeline.

[HIGH] LK004  model.py:17
         random split used although grouping columns are present (patient)
         -> Rows sharing a patient, scaffold or batch land on both sides of a random
            split, so the held-out score is optimistic. Use GroupKFold.

[HIGH] LK020  explore.ipynb:0
         code cells were not executed top to bottom (execution_count order: [7, 3])
------------------------------------------------------------
3 high, 1 medium, 0 low (4 total)
```

Exit code is non-zero when a high-severity finding is present, so it works as a CI gate.

## Why

Published machine-learning results in biology and medicine are routinely optimistic for
reasons that are visible in the source code: a scaler fitted on the whole matrix, feature
selection run before the split, SMOTE applied to the full table, a random split over rows
that share a patient or a molecular scaffold, a notebook whose saved outputs cannot be
reproduced by Run All.

These are not subtle statistical questions. They are five-line patterns that a parser can
see. `leakaudit` has no dependencies beyond the standard library, reads nothing but your
code, and takes under a second on a typical repository.

## Install

```bash
pip install leakaudit
```

Python 3.9 or newer. No third-party dependencies.

## Use

```bash
leakaudit .                              # scan a repository
leakaudit notebooks/model.ipynb          # scan one notebook
leakaudit . -f markdown -o AUDIT.md      # a report you can attach to a paper or PR
leakaudit . -f json -o audit.json        # machine-readable
leakaudit . --ignore LK005,LK032         # suppress rules you have decided about
leakaudit . --fail-on medium             # stricter CI gate
leakaudit . --fail-on never              # report only, never fail
```

### As a CI gate

```yaml
- name: Check for data leakage
  run: |
    pip install leakaudit
    leakaudit . --fail-on high
```

## Rules

| ID | Severity | What it catches |
|---|---|---|
| `LK001` | medium | A scaler, imputer or decomposition fitted before the train/test split |
| `LK002` | high | Feature selection run before the split |
| `LK003` | high | SMOTE or another resampler applied outside the training fold |
| `LK004` | high | A random split although patient / scaffold / batch columns are present |
| `LK005` | medium | `train_test_split()` with no `random_state` |
| `LK006` | high | The held-out set passed as `eval_set=` or `validation_data=` |
| `LK020` | high | Notebook cells were not executed top to bottom |
| `LK021` | medium | Notebook partially executed — some cells never ran |
| `LK022` | medium | `!pip install` inside a notebook with no version pin |
| `LK030` | high | Unpinned entries in `requirements.txt` |
| `LK031` | high | No `requirements.txt`, `environment.yml`, `pyproject.toml` or lock file |
| `LK032` | medium | No Python version declared anywhere in the repository |

`LK032` is not pedantry. In a benchmark of a cheminformatics classifier across three
environments, moving the CPython patch release alone shifted Matthews correlation by
0.047, while perturbing the input features at the 1e-13 level changed nothing at all.
If the interpreter is not recorded, the number in your table is not reproducible.

## Where the severities come from

Most leakage checklists grade every leak as equally fatal. These grades come from a
measurement instead. In a companion study — four validation protocols, three prediction
tasks, three public lung-cancer expression cohorts, the same classifier throughout, so
every difference comes from the protocol alone — the three classic leaks did not behave
alike:

| Leak | Rule | Median AUC inflation | Paired test |
|---|---|---|---|
| Features selected on all data | `LK002` | **+0.093** | p < 1e-6 |
| Split by sample, not by patient | `LK004` | +0.016 | p = 0.18 |
| Scaled on all data | `LK001` | +0.004 | p = 0.35 |

Only feature selection outside the fold inflated the estimate detectably, which is why
`LK002` is high and `LK001` is medium. `LK004` stays high because the same study showed
*when* it bites: the group leak needs the label to be a property of the group. Where each
patient contributes one sample of each class, recognising the patient is actively
anti-predictive — on synthetic data with that structure the leaky protocol scored 0.03,
far below chance.

The same study is worth reading for a result these rules cannot reach: the honest
cross-validated AUC was 0.85 and the external-cohort AUC was 0.52, inside the
label-permuted chance band, because a classifier told the two cohorts apart at AUC 1.00.
Removing every leak would have moved the number by 0.09; validating externally moved it
by 0.33. **No static analyser substitutes for an external test set.**

Study, data and code: https://github.com/TilakSharma07/omics-ml-leakage-audit

## False positives

Run against the 671 Python files of the scikit-learn source tree, `leakaudit` finished in
0.1 s and raised **no code-level findings** — only the two repository-level ones that are
correct for an installed package (no environment file, no declared Python version).
Flagging correct code is the failure mode that makes a linter get uninstalled, so the
test fixtures include a correct pipeline that must stay silent.

## What this tool does not do

Read this part before you trust a clean report.

- **Static analysis only.** It reads code, never data. It cannot see duplicated rows
  across your splits, a label that is a deterministic function of a feature, or a target
  that was computed from the thing you are predicting.
- **Line order is the proxy for execution order.** A leak expressed across function
  boundaries or through a helper module can be missed.
- **A clean report is not proof of correctness.** It means these twelve patterns are
  absent, nothing more.
- **`LK004` is a prompt, not a verdict.** If your rows genuinely are independent, the
  grouping column is incidental and you should silence the rule with `--ignore LK004`.

A tool that claimed otherwise would be selling you something.

## Related work

`leakaudit` is deliberately narrow. For data-level checks it pairs well with
[deepchecks](https://github.com/deepchecks/deepchecks) and
[great-expectations](https://github.com/great-expectations/great_expectations); for
general code quality, with [ruff](https://github.com/astral-sh/ruff). None of those
look for leakage patterns in split order, and none read notebook execution counts.

## Contributing

False positives are bugs and are the most useful thing you can report. Open an issue
with the smallest snippet that triggers it.

```bash
git clone https://github.com/TilakSharma07/leakaudit
cd leakaudit
pip install -e ".[dev]"
pytest
```

## Author

Tilak Sharma — M.Sc. Botany, bioinformatics and reproducibility.
ORCID [0009-0002-8764-904X](https://orcid.org/0009-0002-8764-904X) ·
tilaksharma273@gmail.com

The rules here come out of work on environment-driven variance in cheminformatics
models and on leakage audits of published omics pipelines. If you need a deeper,
manual review of a specific pipeline — data-level leakage checks, split design, a
written report you can cite in a response to reviewers — that is available as paid
work; email me.

## Licence

MIT.
