import getpass
import json
import logging
import uuid
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from langfuse.experiment import ExperimentItem

from cases import AnalystOutput

logger = logging.getLogger(__name__)


class FraudInvestigationTask:
    """Langfuse-compatible task wrapper for fraud case investigations.

    This class implements the ``TaskFunction`` callable protocol expected by
    Langfuse experiments: ``__call__(*, item, **kwargs)``.

    A single task instance owns:

    - One fraud investigation agent.
    - One ADK runner used to execute agent calls.

    Parameters
    ----------
    agent : LlmAgent | None, optional
        Pre-configured fraud investigation agent to use. If ``None``, the default
        factory ``create_fraud_investigation_agent()`` is used.

    Examples
    --------
    >>> # Create a task with the default agent:
    >>> task = FraudInvestigationTask()
    >>> isinstance(task, FraudInvestigationTask)
    True
    >>> # Create a task with a custom agent:
    >>> from aieng.agent_evals.fraud_investigation import create_fraud_investigation_agent
    >>> custom_agent = create_fraud_investigation_agent(name="fraud_custom")
    >>> task = FraudInvestigationTask(agent=custom_agent)
    """

    def __init__(self, *, agent: LlmAgent | None = None) -> None:
        """Initialize the fraud task with an agent and runner."""
        self._agent = agent
        self._runner = Runner(
            app_name="fraud_investigation",
            agent=self._agent,
            session_service=InMemorySessionService(),
            auto_create_session=True,
        )

    async def __call__(self, *, item: ExperimentItem, **kwargs: Any) -> dict[str, Any] | None:
        """Run one fraud investigation case and return structured output.

        Parameters
        ----------
        item : ExperimentItem
            One Langfuse experiment item. This can be:

            - A dict-like local item with an ``"input"`` key.
            - A Langfuse dataset item object with an ``input`` attribute.

            The input payload is serialized to JSON and passed as the user
            message to the agent.
        **kwargs : Any
            Additional keyword arguments forwarded by Langfuse. They are
            accepted for protocol compatibility and ignored by this task.

        Returns
        -------
        dict[str, Any] | None
            Parsed analyst output as a dictionary if a valid final response was
            produced, otherwise ``None``.

        Notes
        -----
        The method first attempts strict schema parsing with
        ``AnalystOutput.model_validate_json``. If that fails, it falls back to a
        direct ``json.loads`` parse and validates the resulting object.
        """
        item_input = item.get("input") if isinstance(item, dict) else item.input
        serialized_input = json.dumps(item_input, ensure_ascii=False, indent=2)
        message = types.Content(parts=[types.Part(text=serialized_input)], role="user")

        final_text: str | None = None
        async for event in self._runner.run_async(
            session_id=str(uuid.uuid4()), user_id=getpass.getuser(), new_message=message
        ):
            print("current event author:")
            print(event.author)
            print("is final response:")
            print(event.is_final_response())
            if event.is_final_response() and event.content and event.content.parts and (event.author == "coordinator"):
                final_text = "".join(part.text or "" for part in event.content.parts if part.text)
                print("final_text author:")
                print(event.author)
                print("final_text:")
                print(final_text)

        if not final_text:
            metadata = item.get("metadata", {}) if isinstance(item, dict) else item.metadata
            case_id = metadata.get("id") if metadata else "unknown"
            logger.warning("No analyst output produced for case_id=%s", case_id)
            return None

        # Prefer strict schema parse first if output_schema is respected.
        try:
            return AnalystOutput.model_validate_json(final_text.strip()).model_dump()
        except Exception:
            # fallback: extract JSON substring if needed
            return AnalystOutput.model_validate(json.loads(final_text)).model_dump()

    async def close(self) -> None:
        """Close runner and database connections used by this task instance.

        Notes
        -----
        This method should be called when the task instance is no longer needed,
        especially in long-running processes or repeated evaluation runs.
        """
        await self._runner.close()
