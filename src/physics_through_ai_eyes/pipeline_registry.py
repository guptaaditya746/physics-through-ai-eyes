"""Kedro pipeline registration."""
from kedro.pipeline import Pipeline, node
from .stages import parse_measurement, make_report


def register_pipelines():
    workflow = Pipeline([
        node(parse_measurement, "params:example", "measurement", name="parse"),
        node(make_report, "measurement", "report", name="report"),
    ])
    return {"__default__": workflow}
