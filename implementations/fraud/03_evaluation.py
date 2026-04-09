import os
from pathlib import Path
import json
from typing import Any

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from aieng.agent_evals.async_client_manager import AsyncClientManager
# from aieng.agent_evals.aml_investigation.graders.item import item_level_deterministic_grader
# from aieng.agent_evals.aml_investigation.graders.run import run_level_grader
from aieng.agent_evals.aml_investigation.graders.trace import trace_deterministic_grader
from aieng.agent_evals.aml_investigation.task import AmlInvestigationTask
from aieng.agent_evals.evaluation import run_experiment_with_trace_evals
from aieng.agent_evals.langfuse import upload_dataset_to_langfuse
from dotenv import load_dotenv

from langfuse import Langfuse
from langfuse import Evaluation
from langfuse.experiment import ExperimentItemResult


import sys
from dotenv import load_dotenv

sys.path.append("/home/coder/eval-agents/implementations/fraud")


from cases import CaseRecord
from task import FraudInvestigationTask
from agent import agent_coordinator


load_dotenv(verbose=True)


CASES_PATH = Path("/home/coder/eval-agents/implementations/fraud/fraud_cases.jsonl")
DATASET_NAME = "fusca_fraud_cases_2"


# load cases
raw_cases = [json.loads(line) for line in CASES_PATH.read_text().splitlines() if line.strip()]
cases = [CaseRecord.model_validate(raw_case) for raw_case in raw_cases]

# load langfuse client
client_manager = AsyncClientManager.get_instance()
langfuse_client = client_manager.langfuse_client


# --------------------------
# upload to Langfuse
# --------------------------

# create the dataset
langfuse_client.create_dataset(name=DATASET_NAME)

case = cases[0]

# populate the dataset
for case in cases:
    langfuse_client.create_dataset_item(
        dataset_name=DATASET_NAME,
        input=case.input.model_dump(),
        expected_output=case.expected_output.model_dump(),
    )


# --------------------------
# define the evaluators
# --------------------------

def item_level_deterministic_grader(
    input: dict[str, Any],
    output: dict[str, Any],
    expected_output: dict[str, Any],
    # metadata: dict[str, Any] | None = None,
    # **kwargs: Any,
) -> list[Evaluation]:
    # Evaluate fraud prediction correctness
    expected_is_fraud = expected_output["is_fraud"]
    predicted_is_fraud = output["is_fraud"]
    is_fraud_correct = predicted_is_fraud == expected_is_fraud

    return [
        Evaluation(
            name="is_fraud_correct",
            value=1.0 if is_fraud_correct else 0.0,
            metadata={
                "expected": expected_is_fraud,
                "actual": predicted_is_fraud,
            },
        )
    ]


def run_level_grader(item_results: list[ExperimentItemResult], **kwargs: Any) -> list[Evaluation]:
    fraud_expected: list[bool] = []
    fraud_predicted: list[bool] = []
    is_fraud_precision = 0.0

    for item_result in item_results:
        expected_output = getattr(item_result.item, "expected_output", None)
        predicted_output = item_result.output

        expected_is_fraud: bool = get_field(expected_output, "is_fraud")
        predicted_is_fraud: bool = get_field(predicted_output, "is_fraud")
        if expected_is_fraud is not None and predicted_is_fraud is not None:
            fraud_expected.append(expected_is_fraud)
            fraud_predicted.append(predicted_is_fraud)

        precision, recall, f1, _ = precision_recall_fscore_support(
            fraud_expected, fraud_predicted, average="binary", pos_label=True, zero_division=0
        )
        is_fraud_precision = float(precision)

    return [
        Evaluation(
            name="is_fraud_precision",
            value=is_fraud_precision,
            metadata={"valid_items": len(fraud_expected)},
        ),
    ]



# --------------------------
# run the task
# --------------------------

task = FraudInvestigationTask(agent=agent_coordinator)
dataset = langfuse_client.get_dataset(DATASET_NAME)

result = dataset.run_experiment(
    name="fusca-fraud-evaluation",
    # run_name=run_name,
    description="first evaluation",
    task=task,
    evaluators=[item_level_deterministic_grader],
    composite_evaluator=composite_evaluator,
    run_evaluators=[run_level_grader],
    max_concurrency=4,
    # metadata=metadata,
)




