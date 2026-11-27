"""Static rules for detecting data leakage and reproducibility defects."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass


@dataclass
class Finding:
    rule: str
    severity: str          # "high" | "medium" | "low"
    path: str
    line: int
    message: str
    hint: str = ""

    def as_dict(self) -> dict:
        return {
            "rule": self.rule, "severity": self.severity, "path": self.path,
            "line": self.line, "message": self.message, "hint": self.hint,
        }


# --- vocabularies -----------------------------------------------------------

SPLIT_FUNCS = {"train_test_split"}

GROUP_SPLITTERS = {
    "GroupKFold", "StratifiedGroupKFold", "GroupShuffleSplit",
    "LeaveOneGroupOut", "LeavePGroupsOut",
}

TRANSFORMERS = {
    "StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler",
    "Normalizer", "QuantileTransformer", "PowerTransformer",
    "SimpleImputer", "KNNImputer", "IterativeImputer",
    "PCA", "TruncatedSVD", "KernelPCA", "FactorAnalysis", "NMF",
    "OneHotEncoder", "OrdinalEncoder", "TargetEncoder",
}

SELECTORS = {
    "SelectKBest", "SelectPercentile", "SelectFromModel", "RFE", "RFECV",
    "VarianceThreshold", "SelectFpr", "SelectFdr", "SelectFwe",
    "GenericUnivariateSelect",
}

RESAMPLERS = {
    "SMOTE", "SMOTENC", "SMOTEN", "BorderlineSMOTE", "SVMSMOTE", "KMeansSMOTE",
    "ADASYN", "RandomOverSampler", "RandomUnderSampler", "NearMiss",
    "TomekLinks", "SMOTETomek", "SMOTEENN", "ClusterCentroids",
}

PIPELINE_CTORS = {"Pipeline", "make_pipeline", "ColumnTransformer",
                  "make_column_transformer"}

TRAIN_LIKE = re.compile(r"(^|[_.])(train|tr|trn|fit|dev)([_.]|$)", re.I)
TEST_LIKE = re.compile(r"(^|[_.])(test|tst|holdout|hold_out|eval|val|valid)([_.]|$)", re.I)

# Column names that imply the rows are not independent.
GROUP_TOKENS = re.compile(
    r"(patient|subject|donor|sample_id|sampleid|individual|participant|"
    r"scaffold|smiles|inchikey|compound|molecule_id|ligand|series|"
    r"cluster|family|batch|plate|site|center|centre|replicate|timepoint|"
    r"gene_family|strain|isolate|accession|cell_line|cellline)",
    re.I,
)


def _name_of(node: ast.AST) -> str:
    """Dotted name for Name/Attribute/Call nodes; '' otherwise."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _name_of(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Call):
        return _name_of(node.func)
    return ""


def _leaf(dotted: str) -> str:
    return dotted.rsplit(".", 1)[-1] if dotted else ""


class _Collector(ast.NodeVisitor):
    """One pass: record bindings, call sites and string constants."""

    def __init__(self) -> None:
        self.var_class: dict[str, str] = {}      # sc -> StandardScaler
        self.calls: list[tuple[int, ast.Call]] = []
        self.strings: list[str] = []
        self.piped: set[str] = set()             # names handed to a Pipeline
        self.names_used: set[str] = set()

    def visit_Assign(self, node: ast.Assign) -> None:
        if isinstance(node.value, ast.Call):
            cls = _leaf(_name_of(node.value.func))
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    self.var_class[tgt.id] = cls
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append((node.lineno, node))
        if _leaf(_name_of(node.func)) in PIPELINE_CTORS:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    self.piped.add(sub.id)
                elif isinstance(sub, ast.Call):
                    self.piped.add(_leaf(_name_of(sub.func)))
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            self.strings.append(node.value)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        self.names_used.add(node.id)
        self.generic_visit(node)


def _estimator_of(call: ast.Call, col: _Collector) -> str:
    """Class name behind `obj.fit(...)` / `StandardScaler().fit(...)`."""
    if not isinstance(call.func, ast.Attribute):
        return ""
    recv = call.func.value
    if isinstance(recv, ast.Name):
        return col.var_class.get(recv.id, "")
    if isinstance(recv, ast.Call):
        return _leaf(_name_of(recv.func))
    return ""


def _arg_names(call: ast.Call) -> list[str]:
    return [_name_of(a) for a in call.args if _name_of(a)]


def analyse_source(src: str, path: str) -> list[Finding]:
    """Run every static rule over one Python source string."""
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return [Finding("LK000", "low", path, exc.lineno or 0,
                        f"could not parse ({exc.msg}); file skipped")]

    col = _Collector()
    col.visit(tree)
    out: list[Finding] = []

    split_lines = [ln for ln, c in col.calls if _leaf(_name_of(c.func)) in SPLIT_FUNCS]
    cv_split_lines = [
        ln for ln, c in col.calls
        if isinstance(c.func, ast.Attribute) and c.func.attr == "split"
    ]
    first_split = min(split_lines + cv_split_lines) if (split_lines or cv_split_lines) else None

    used_classes = {col.var_class.get(n, "") for n in col.names_used} | {
        _leaf(_name_of(c.func)) for _, c in col.calls
    }
    uses_group_splitter = bool(used_classes & GROUP_SPLITTERS)

    for lineno, call in col.calls:
        fname = _leaf(_name_of(call.func))
        kwargs = {k.arg for k in call.keywords if k.arg}

        # LK005 - unseeded split
        if fname in SPLIT_FUNCS and "random_state" not in kwargs:
            out.append(Finding(
                "LK005", "medium", path, lineno,
                "train_test_split() called without random_state",
                "Pass random_state=<int> so the split is the same on every run.",
            ))

        # LK004 - independent-row assumption
        if fname in SPLIT_FUNCS and not uses_group_splitter:
            hits = sorted({m.group(0).lower()
                           for s in col.strings for m in [GROUP_TOKENS.search(s)] if m})
            if hits:
                out.append(Finding(
                    "LK004", "high", path, lineno,
                    "random split used although grouping columns are present "
                    f"({', '.join(hits[:4])})",
                    "Rows sharing a patient, scaffold or batch land on both sides of a "
                    "random split. This inflates the held-out score only when the group "
                    "itself predicts the label - a patient-level label with repeated "
                    "samples, for example; where each patient contributes one sample of "
                    "each class the same structure is anti-predictive. Measured at "
                    "+0.016 AUC (p = 0.18) across three lung-cancer cohorts. Use "
                    "GroupKFold or StratifiedGroupKFold where the label is a property "
                    "of the group.",
                ))

        if not isinstance(call.func, ast.Attribute):
            continue
        method = call.func.attr
        est = _estimator_of(call, col)
        recv = _name_of(call.func.value)
        exempt = recv in col.piped or est in col.piped

        # LK001 / LK002 - transform or select fitted before the split
        if method in {"fit", "fit_transform"} and est and first_split is not None \
                and lineno < first_split and not exempt:
            args = _arg_names(call)
            on_train = any(TRAIN_LIKE.search(a) for a in args)
            if not on_train:
                if est in TRANSFORMERS:
                    out.append(Finding(
                        "LK001", "medium", path, lineno,
                        f"{est}.{method}() runs on line {lineno}, before the split on "
                        f"line {first_split}",
                        "Statistics from the held-out rows reach the training data. "
                        "Measured at +0.004 AUC (p = 0.35) across three lung-cancer "
                        "cohorts, so this is usually small - but it is free to avoid: "
                        "fit the transformer on the training split only, or wrap it in "
                        "a Pipeline passed to cross-validation.",
                    ))
                elif est in SELECTORS:
                    out.append(Finding(
                        "LK002", "high", path, lineno,
                        f"feature selection ({est}) runs on line {lineno}, before the "
                        f"split on line {first_split}",
                        "Selecting features on the whole table lets held-out labels pick "
                        "the features. This is the largest leak measured across three "
                        "lung-cancer cohorts: +0.093 AUC, p < 1e-6. Select inside the "
                        "training fold.",
                    ))

        # LK003 - resampling outside the training fold
        if method == "fit_resample" and est in RESAMPLERS and not exempt:
            if first_split is None or lineno < first_split:
                out.append(Finding(
                    "LK003", "high", path, lineno,
                    f"{est}.fit_resample() is applied before the split",
                    "Synthetic rows interpolated from held-out samples end up in "
                    "training. Resample inside the fold, e.g. imblearn.pipeline.Pipeline.",
                ))
            else:
                args = _arg_names(call)
                if args and not any(TRAIN_LIKE.search(a) for a in args):
                    out.append(Finding(
                        "LK003", "medium", path, lineno,
                        f"{est}.fit_resample() does not clearly act on a training split",
                        "Confirm the input is the training fold only.",
                    ))

    # LK006 - held-out data steering the fit
    for lineno, call in col.calls:
        for kw in call.keywords:
            if kw.arg in {"eval_set", "validation_data", "X_val", "eval_group"}:
                txt = ", ".join(n for n in (_name_of(x) for x in ast.walk(kw.value)) if n)
                if TEST_LIKE.search(txt or ""):
                    out.append(Finding(
                        "LK006", "high", path, lineno,
                        f"held-out data passed as {kw.arg}=",
                        "Early stopping or model selection on the test set turns it into "
                        "a second training set. Carve a separate validation split.",
                    ))
    return out
