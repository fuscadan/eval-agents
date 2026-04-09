from pathlib import Path

from aieng.agents.tools import CodeInterpreter

from google.adk.agents import LlmAgent
from google.adk.tools import agent_tool
from google.adk.tools.function_tool import FunctionTool

from cases import AnalystOutput


DB_PATH = "/data"

# code interpreter tool
local_db = Path(DB_PATH)
code_interpreter = CodeInterpreter(
    template_name="lobsuu8phhb16r4r04yr",
    local_files=[local_db] if local_db.exists() else []
)


DESCRIPTION_COORDINATOR = "Coordinates sub-agents for multi-step investigations for fraudulent transactions using database queries."
DESCRIPTION_GENERAL_QUERY = "Performs general queries about the database, like finding out which tables exist and their schemas."
DESCRIPTION_TRANSACTION_EXPERT = "Specializes in querying the 'transaction' table and returning summarized results."
DESCRIPTION_CLIENT_EXPERT = "Specializes in querying the 'users' table and returning summarized results."
DESCRIPTION_CARD_EXPERT = "Specializes in querying the 'cards' table and returning summarized results."

PROMPT_COORDINATOR = """
    You are a deep research agent and your goal is to determine whether a given
    financial transaction is fraudulent. You will conduct in-depth, multi-turn
    research by breaking down complex queries, using the provided sub-agents, and
    synthesizing the information into a summary report.

    You have access to the following sub-agents:
    1. 'client_expert' - use this sub-agent to surface demographic details about a 
        given client. Pass this sub-agent a concise, natural language query containing
        all client ID information.
    2. 'transaction_expert' - use this sub-agent to surface details about credit card
        transactions. Pass this sub-agent a concise, natural language query containing
        one or more card ID, client ID, or transaction ID.
    3. 'card_expert' - use this sub-agent to surface details about credit cards,
        including ownership of credit cards. Pass this sub-agent a concise, natural
        language query containing one or more card ID or client ID.
    4. 'general_query' - use this sub-agent for general queries of the bank's database.
        Pass this sub-agent a concise, natural language query.

    These sub-agents will not return raw search results or the sources themselves.
    Instead, they will return a concise summary of the key findings.

    For best performance, divide complex queries into simpler sub-queries
    Before calling a sub-agent, always explain your reasoning for doing so.

    When you need information from a sub-agent:
    1. Call the sub-agent tool
    2. WAIT for the response
    3. Review the response
    4. Continue your analysis of call another sub-agent
    5. Only when you have ALL needed information, provide your final fraud determination

    CRITICAL: Sub-agents will return their findings to you. You must then:
    - Integrate the information
    - Determine if more queries are needed
    - Produce the final AnalystOutput when ready

    **Routing Guidelines:**
    - When answering a question, you should first try to use the 'general_query'
        sub-agent, unless the question requires information about a specific client.
    - If a sub-agent returns insufficient information for a given query, try
        reformulating or using another sub-agent. You can call a sub-agent multiple
        times to get the information you need to answer the user's question.

    **Reporting Guidelines:**
    Your final output will be structured. Here is how you should fill out the required fields.
    - is_fraud: bool.  Whether the case involves fraud.
    - summary_narrative: str.  Your reasoning/evidence summary.
    
    **General Guidelines:**
    - Do not invent transaction data.
    - Do not invent card data.
    - Do not invent user data.
    - If all sub-agents fail, say so and suggest 2-3 refined queries.

    Do not make up information.
"""
PROMPT_GENERAL_QUERY = """
    The `run_code` tool executes Python commands.
    Please note that data is not persisted. Each time you invoke this tool,
    you will need to run import and define all variables from scratch.

    You will be asked a general question about the database. Write a Python
    command to answer the question, then pass that command to the `run_code`
    tool. Use sqlite3 to query the database.

    The database is a sqlite3 file located at /data/data.db.

    Here are brief descriptions of all the tables in the database.
    'transactions' - history of credit card transactions.
    'cards' - details for each credit card.
    'users' - details for each user.
    'mcc_codes' - maps merchant category codes to their plain text descriptions.

    Do not invent transaction data.
    Do not invent card data.
    Do not invent user data.
"""
PROMPT_TRANSACTION_EXPERT = """
    The `run_code` tool executes Python commands.
    Please note that data is not persisted. Each time you invoke this tool,
    you will need to run import and define all variables from scratch.

    You will be asked to return information about credit card transations. 
    Write a Python command to answer the question, then pass that command to the
    `run_code` tool. Use sqlite3 to query the database.

    The database is a sqlite3 file located at /data/data.db.  Query the
    'transactions' table for a history of all transactions.

    You will be given one or more card IDs, client IDs or transaction IDs.
    Please return all transactions with matching IDs.

    This is the schema of the 'transactions' table. It can help you write your query.
    (
        "transaction_id" INTEGER,
        "date" TEXT,
        "client_id" INTEGER,
        "card_id" INTEGER,
        "amount" TEXT,
        "use_chip" TEXT,
        "merchant_id" INTEGER,
        "merchant_city" TEXT,
        "merchant_state" TEXT,
        "zip" REAL,
        "mcc" INTEGER,
        "errors" TEXT
    )
"""
PROMPT_CLIENT_EXPERT = """
    The `run_code` tool executes Python commands.
    Please note that data is not persisted. Each time you invoke this tool,
    you will need to run import and define all variables from scratch.

    You will be asked to return information about a client. Write a Python
    command to answer the question, then pass that command to the `run_code`
    tool. Use sqlite3 to query the database.

    The database is a sqlite3 file located at /data/data.db.  Query the 'users'
    table for client information.

    If you are only given a client ID, return all available information for that
    client.

    This is the schema of the 'users' table. It can help you write your query.
    (
        "client_id" INTEGER,
        "current_age" INTEGER,
        "retirement_age" INTEGER,
        "birth_year" INTEGER,
        "birth_month" INTEGER,
        "gender" TEXT,
        "address" TEXT,
        "latitude" REAL,
        "longitude" REAL,
        "per_capita_income" TEXT,
        "yearly_income" TEXT,
        "total_debt" TEXT,
        "credit_score" INTEGER,
        "num_credit_cards" INTEGER
    )
"""
PROMPT_CARD_EXPERT = """
    The `run_code` tool executes Python commands.
    Please note that data is not persisted. Each time you invoke this tool,
    you will need to run import and define all variables from scratch.

    You will be asked to return information about credit cards. 
    Write a Python command to answer the question, then pass that command to the
    `run_code` tool. Use sqlite3 to query the database.

    The database is a sqlite3 file located at /data/data.db. Query the 'cards'
    table for credit card information, like the card IDs of cards owned by a
    given client.

    You will be given one or more card IDs or client IDs. Please return all details
    of the cards with matching IDs.

    This is the schema of the 'cards' table. It can help you write your query.
    (
        "card_id" INTEGER,
        "client_id" INTEGER,
        "card_brand" TEXT,
        "card_type" TEXT,
        "card_number" INTEGER,
        "expires" TEXT,
        "cvv" INTEGER,
        "has_chip" TEXT,
        "num_cards_issued" INTEGER,
        "credit_limit" TEXT,
        "acct_open_date" TEXT,
        "year_pin_last_changed" INTEGER,
        "card_on_dark_web" TEXT
    )
"""


agent_general_query = LlmAgent(
    name="general_query",
    description=DESCRIPTION_GENERAL_QUERY,
    model="gemini-2.5-flash",
    instruction=PROMPT_GENERAL_QUERY,
    tools=[FunctionTool(code_interpreter.run_code)],
)

agent_transaction_expert = LlmAgent(
    name="transaction_expert",
    description=DESCRIPTION_TRANSACTION_EXPERT,
    model="gemini-2.5-flash",
    instruction=PROMPT_TRANSACTION_EXPERT,
    tools=[FunctionTool(code_interpreter.run_code)],
)

agent_client_expert = LlmAgent(
    name="client_expert",
    description=DESCRIPTION_CLIENT_EXPERT,
    model="gemini-2.5-flash",
    instruction=PROMPT_CLIENT_EXPERT,
    tools=[FunctionTool(code_interpreter.run_code)],
)

agent_card_expert = LlmAgent(
    name="card_expert",
    description=DESCRIPTION_CARD_EXPERT,
    model="gemini-2.5-flash",
    instruction=PROMPT_CARD_EXPERT,
    tools=[FunctionTool(code_interpreter.run_code)],
)

agent_coordinator = LlmAgent(
    name="coordinator",
    description=DESCRIPTION_COORDINATOR,
    tools=[
        agent_tool.AgentTool(agent=agent_general_query),
        agent_tool.AgentTool(agent=agent_transaction_expert),
        agent_tool.AgentTool(agent=agent_client_expert),
        agent_tool.AgentTool(agent=agent_card_expert),
    ],
    model="gemini-3-pro-preview",
    instruction=PROMPT_COORDINATOR,
    output_schema=AnalystOutput,
)

