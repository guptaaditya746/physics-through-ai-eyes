"""Register answer-contract and manually tracked motion pipelines."""
from kedro.pipeline import Pipeline, node
from .contract_stages import validate_answer_record, validation_report
from .track_stages import estimate_motion, describe_motion


def register_pipelines():
    validation = Pipeline([
        node(validate_answer_record, "params:example", "parsed_answer", name="validate_answer"),
        node(validation_report, "parsed_answer", "answer_report", name="report_answer"),
    ])
    tracking = Pipeline([
        node(estimate_motion, "params:track_example", "motion_estimate", name="estimate_motion"),
        node(describe_motion, "motion_estimate", "motion_report", name="report_motion"),
    ])
    return {
        "__default__": validation,
        "validation": validation,
        "tracking": tracking,
    }
