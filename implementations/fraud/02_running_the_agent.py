# this code is meant to be copy-pasted into a terminal running ipython
# should also work copy-pasting into a notebook

# it's necessary to install Vector's aieng-agents package first
# pip install aieng-agents

import json
from pathlib import Path
import sys
from dotenv import load_dotenv

sys.path.append("/home/coder/eval-agents/implementations/fraud")

from aieng.agent_evals.langfuse import init_tracing

from cases import CaseRecord
from task import FraudInvestigationTask
from agent import agent_coordinator

load_dotenv(verbose=True)


CASES_PATH = Path("/home/coder/eval-agents/implementations/fraud/fraud_cases.jsonl")


# load cases
raw_cases = [json.loads(line) for line in CASES_PATH.read_text().splitlines() if line.strip()]
cases = [CaseRecord.model_validate(raw_case) for raw_case in raw_cases]


# select a single case
# idx = 0
# idx = 1
# idx = 2
idx = 3
selected_case = cases[idx]


# Run the agent. This makes live LLM calls and may take 2-3 minutes.
init_tracing(service_name="fusca-fraud-agent")
task = FraudInvestigationTask(agent=agent_coordinator)
agent_output = await task(item={"input": selected_case.input.model_dump()})  # type: ignore


# compare to ground truth
ground_truth = selected_case.expected_output

if agent_output is not None:
    is_fraud_match = ground_truth.is_fraud == agent_output["is_fraud"]
    print(is_fraud_match)
