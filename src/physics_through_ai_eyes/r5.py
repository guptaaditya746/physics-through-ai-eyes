"""Public QuantiPhy validation journals, PaulineLi annotations CC BY 4.0.
No media redistributed. Own MRA, oracle scale diagnostic is never deployable.
"""

from collections import defaultdict
from statistics import median

import numpy as np

from .run3_analysis import load_journal, load_labels, mra


def valid(x):
    return x is not None and np.isfinite(x) and x != 0


def decode(values, utility=False):
    candidates = [abs(x) for x in values if valid(x)]
    if not candidates:
        return None
    if not utility:
        return median(candidates)
    return max(candidates, key=lambda x: sum(mra(x, y) for y in candidates))


def anchored(key, group, base):
    value = base[key]["parsed_value"]
    ratios = [
        label["truth"] / abs(base[k]["parsed_value"])
        for k, label in group.items()
        if k != key and valid(base[k]["parsed_value"])
    ]
    if ratios and valid(value):
        return abs(value) * np.exp(median(np.log(ratios)))
    return value


def study(kind, out, labels, previous, **_):
    truth = load_labels(labels)
    if len(truth) != 158 or any(
        r["category"] not in ("S2", "D2", "S3", "D3")
        or not np.isfinite(r["truth"])
        or r["truth"] <= 0
        for r in truth.values()
    ):
        raise ValueError("need 158 complete validation labels")

    def journal(path):
        result = load_journal(path / "predictions.journal.jsonl")
        if set(result) != set(truth):
            raise ValueError("incomplete or mismatched journal")
        return result

    sampling = kind in ("scaling", "utility")
    if sampling:
        base = journal(out / "physics" / "samples5_ctx_f16_p262144")
    else:
        base = journal(previous / "physics" / "sweep_ctx_f16_p262144")
    if kind == "context":
        question = journal(previous / "physics" / "sweep_q_f16_p262144")
    groups = defaultdict(dict)
    for k, row in truth.items():
        groups[row["family"]][k] = row
    pairs = []
    prefixes = []
    for group in groups.values():
        values = []
        prefix = []
        for k, r in group.items():
            y = r["truth"]
            if sampling:
                xs = base[k]["sample_values"]
                if len(xs) != 5:
                    raise ValueError("expected five draws including invalid draws")
                curve = [mra(decode(xs[:n]), y) for n in (1, 3, 5)]
                prefix.append(curve)
                values.append(
                    curve[1:]
                    if kind == "scaling"
                    else [curve[-1], mra(decode(xs, True), y)]
                )
            elif kind == "anchor":
                values.append(
                    [mra(base[k]["parsed_value"], y), mra(anchored(k, group, base), y)]
                )
            else:
                gain = mra(base[k]["parsed_value"], y) - mra(
                    question[k]["parsed_value"], y
                )
                values.append([gain if r["category"][1] == d else np.nan for d in "23"])
        pairs.append(
            [
                np.mean(v) if len(v := np.array(col)[np.isfinite(col)]) else np.nan
                for col in zip(*values)
            ]
        )
        if prefix:
            prefixes.append(np.mean(prefix, axis=0).tolist())
    names = {
        "scaling": ["Median 3", "Median 5"],
        "anchor": ["Raw", "Oracle scale"],
        "context": ["2D gain", "3D gain"],
        "utility": ["Median", "MRA utility"],
    }
    return dict(
        pairs=np.array(pairs),
        unit="families",
        direction=1,
        names=names[kind],
        context="QuantiPhy validation • base f16 • equal family weights • "
        + {
            "context": "prior + depth",
            "anchor": "oracle sibling labels",
            "scaling": "nested samples",
            "utility": "five samples",
        }[kind],
        metric="Context gain" if kind == "context" else "MRA",
        stratified=kind == "context",
        **({"prefix_values": prefixes} if kind == "scaling" else {}),
    )
