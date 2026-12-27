"""Validate fields before rendering the Bristol CSVs and offline report."""

import re
from sys import float_info

from .edge import SCALE
from .experiment import ENCODERS
from .model import DOTS, METRICS, PAIRS, quartets


def check_shape(value, shape, path):
    """Check required keys, nonempty lists, fixed-length arrays, and scalar types."""
    if isinstance(shape, dict):
        if isinstance(value, dict):
            for key, child in shape.items():
                check_shape(value.get(key), child, f"{path}.{key}")
            return
        expected = "an object"
    elif isinstance(shape, (list, tuple)):
        expected = (
            "a nonempty array"
            if isinstance(shape, list)
            else f"an array of length {len(shape)}"
        )
        if isinstance(value, (list, tuple)) and value:
            children = shape * len(value) if isinstance(shape, list) else shape
            if len(value) == len(children):
                for i, (item, child) in enumerate(zip(value, children)):
                    check_shape(item, child, f"{path}[{i}]")
                return
    elif shape is float:
        if type(value) in (int, float) and -float_info.max <= value <= float_info.max:
            return
        expected = "a finite number"
    elif type(value) is shape:
        return
    else:
        expected = {str: "a string", int: "an integer"}[shape]
    raise ValueError(f"invalid Bristol report: {path} must be {expected}")


def check_audit(audit):
    """The additional timing audit is optional in older Bristol reports."""
    if "trigger_timing" in audit:
        timing = audit["trigger_timing"]
        check_shape(
            timing,
            dict(cutoff_us=int, trials=int, trials_all_after_cutoff=int),
            "audit.trigger_timing",
        )
        if (
            timing["cutoff_us"] <= 0
            or timing["trials"] <= 0
            or not 0 <= timing["trials_all_after_cutoff"] <= timing["trials"]
        ):
            raise ValueError("invalid Bristol report: audit.trigger_timing counts")
    if "input_coverage" in audit:
        coverage = audit["input_coverage"]
        check_shape(
            coverage,
            dict(by_depth=[dict(depth_mm=float, cube_trials=int, cube_incomplete=int)]),
            "audit.input_coverage",
        )
        for row in coverage["by_depth"]:
            if not 0 <= row["cube_incomplete"] <= row["cube_trials"]:
                raise ValueError("invalid Bristol report: audit.input_coverage counts")


def validate_report(result):
    """Validate fields consumed by the Bristol CSV, figure, and browser report."""
    groups = quartets()
    policies = ("full", "fixed", "trained", "adaptive", "hindsight")
    cases = ("early_wrong", "early_right", "fallback")
    slots = ("mean_delay", "responses", "no_time", "relative")
    pairs = {"".join(map(str, p)): float for p in PAIRS}
    metrics = dict.fromkeys(METRICS, float)
    trace_shape = dict(
        used=int,
        full=int,
        letter=str,
        predicted=(int, int),
        target=(int, int),
        steps=[dict(ranges=((int, int), (int, int)))],
    )
    check_shape(
        result,
        dict(
            version=str,
            models=dict.fromkeys(("response", *ENCODERS), {}),
            protocol=dict(quartets=tuple(str for _ in groups)),
            audit=dict(candidate_cube=int),
            timing_ms=dict.fromkeys(DOTS, (float, float, float)),
            slot=dict.fromkeys(slots, [dict(correct=int, n=int)]),
            edge=dict(
                n=int,
                early=int,
                wrong_labels=int,
                saved_fraction=float,
                scale=int,
                disagreement=int,
                means=dict.fromkeys(policies, float),
                totals=dict.fromkeys(policies, int),
                examples=dict.fromkeys(cases, trace_shape),
            ),
        ),
        "result",
    )
    if list(result["protocol"]["quartets"]) != groups:
        raise ValueError(
            "invalid Bristol report: protocol.quartets do not match the Bristol groups"
        )
    if result["timing_ms"].keys() != DOTS.keys():
        raise ValueError("invalid Bristol report: timing_ms must cover A through Z")
    if set(result["slot"]) != set(slots):
        raise ValueError("invalid Bristol report: slot has unexpected timing probes")
    check_audit(result["audit"])
    edge = result["edge"]
    if (
        edge["n"] < 1
        or not 0 <= edge["early"] <= edge["n"]
        or not 0 <= edge["wrong_labels"] <= edge["n"]
        or not 0 <= edge["saved_fraction"] <= 1
    ):
        raise ValueError("invalid Bristol report: inconsistent edge counts")
    if edge["scale"] != SCALE or edge["disagreement"] != 0:
        raise ValueError(
            "invalid Bristol report: edge scale or replay disagreement is invalid"
        )

    for key, model in result["models"].items():
        path = f"models.{key}"
        check_shape(
            model,
            dict(
                label=str,
                d=int,
                n=int,
                seen=float,
                held=metrics,
                key_check=float,
                folds=[dict(group=str, n=int, contrast=float, **metrics)],
                reference=dict(
                    at_least=int, actual=float, q05=float, median=float, q95=float
                ),
                equal_count=dict(contrast=float),
                pairs=pairs,
            ),
            path,
        )
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or "<" in model["label"]:
            raise ValueError(
                f"invalid Bristol report: {path} has an invalid name or label"
            )
        if model["pairs"].keys() != pairs.keys():
            raise ValueError(
                f"invalid Bristol report: {path}.pairs has unexpected dot pairs"
            )
        if [fold["group"] for fold in model["folds"]] != groups:
            raise ValueError(
                f"invalid Bristol report: {path}.folds must cover the Bristol groups"
            )
        if any("model" in fold for fold in model["folds"]):
            raise ValueError(
                f"invalid Bristol report: {path}.folds uses the reserved model column"
            )
        if "stress" not in model or key in ENCODERS or model["stress"] is not None:
            check_shape(model.get("stress"), float, f"{path}.stress")

        rates = [
            model["seen"],
            model["key_check"],
            *model["pairs"].values(),
            *(model["held"][k] for k in METRICS),
            *(fold[k] for fold in model["folds"] for k in METRICS),
        ]
        if model["stress"] is not None:
            rates.append(model["stress"])
        if any(not 0 <= rate <= 1 for rate in rates):
            raise ValueError(f"invalid Bristol report: rate outside [0,1] in {path}")
        if (
            model["n"] < 1
            or model["d"] < 1
            or sum(f["n"] for f in model["folds"]) != model["n"]
        ):
            raise ValueError(f"invalid Bristol report: inconsistent {path} counts")

    for name, rows in result["slot"].items():
        path = f"slot.{name}"
        if any(not (0 <= row["correct"] <= row["n"] and row["n"] > 0) for row in rows):
            raise ValueError(f"invalid Bristol report: {path} has invalid trial counts")

    for name in cases:
        path = f"edge.examples.{name}"
        trace = edge["examples"][name]
        if any(bit not in (0, 1) for bit in (*trace["target"], *trace["predicted"])):
            raise ValueError(f"invalid Bristol report: non-binary decision at {path}")
        if trace["letter"] not in DOTS:
            raise ValueError(
                f"invalid Bristol report: {path}.letter must be an A–Z letter"
            )
        if not 1 <= trace["used"] == len(trace["steps"]) <= trace["full"] <= 1 + 3 * 16:
            raise ValueError(
                f"invalid Bristol report: {path} has inconsistent byte counts"
            )
        for i, step in enumerate(trace["steps"]):
            block = step.get("block")
            if (
                "block" not in step
                or (i == 0 and block is not None)
                or (i > 0 and (type(block) is not int or not 1 <= block <= 3))
            ):
                raise ValueError(
                    f"invalid Bristol report: {path}.steps[{i}].block is invalid"
                )
