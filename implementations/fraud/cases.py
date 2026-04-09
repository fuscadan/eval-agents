from enum import Enum
from pydantic import BaseModel, Field


class FraudPattern(str, Enum):
    """Enumeration of fraud pattern types."""

    FRAUD_TYPE_1 = "FRAUD_TYPE_1"
    # FRAUD_TYPE_2 = "FRAUD_TYPE_2"
    NONE = "NONE"


class CaseFile(BaseModel):
    """Metadata for a fraud case file."""

    case_id: str = Field(..., description="Unique identifier for the case.")
    seed_transaction_id: str = Field(
        ...,
        description=(
            "The transaction ID that seeded the fraud attempt. This is typically the last "
            "transaction in the pattern."
        ),
    )
    seed_timestamp: str = Field(..., description="The timestamp of the seed transaction.")
    window_start: str = Field(..., description="The start timestamp of the case window.")
    trigger_label: str = Field(..., description="Upstream alert/review trigger label or heuristic hint for this case.")


class GroundTruth(BaseModel):
    """Ground truth information for a fraud case."""

    is_fraud: bool = Field(..., description="Whether the case involves fraud.")
    # pattern_type: FraudPattern = Field(..., description="The type of fraud pattern in the case.")
    # pattern_description: str = Field(..., description="A short description of the fraud pattern.")
    # attempt_transaction_ids: str = Field(
    #     ..., description="Comma-separated list of transaction IDs involved in the fraud attempt."
    # )


class AnalystOutput(BaseModel):
    """Analyst notes for a fraud case."""

    is_fraud: bool = Field(..., description="Whether the case involves fraud.")
    summary_narrative: str = Field(..., description="Analyst's reasoning/evidence summary.")
    # pattern_type: FraudPattern = Field(..., description="The type of fraud pattern in the case.")
    # pattern_description: str = Field(..., description="A short description of the fraud pattern.")
    # flagged_transaction_ids: str = Field(
    #     ..., description="A string of comma-separated transaction IDs that make up the fraud pattern."
    # )

class CaseRecord(BaseModel):
    """Combined case file and ground truth record."""

    input: CaseFile = Field(..., description="Metadata for the fraud case.")
    expected_output: GroundTruth = Field(..., description="Ground truth information for the fraud case.")
    output: AnalystOutput | None = Field(
        default=None,
        description="Optional analyst output for the fraud case. Typically populated after investigation.",
    )
