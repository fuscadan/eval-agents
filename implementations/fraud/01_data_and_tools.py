# pip install aieng-agents

from pathlib import Path
import sys

sys.path.append("/home/coder/eval-agents/implementations/fraud")

# from aieng.agent_evals.aml_investigation.data import download_dataset_file, normalize_transactions_data
# from aieng.agent_evals.tools.sql_database import ReadOnlySqlDatabase
from aieng.agents.tools import CodeInterpreter
from dotenv import load_dotenv

from cases import (
    CaseFile,
    CaseRecord,
    GroundTruth,
    FraudPattern,
)

DB_PATH = "/data"
CASES_PATH = Path("/home/coder/eval-agents/implementations/fraud/fraud_cases.jsonl")
# AGENT_LLM_NAMES = {
#     "worker": "gemini-2.5-flash",
#     "manager": "gemini-2.5-pro",
# }


# # Setting the notebook directory to the project's root folder
# if Path("").absolute().name == "eval-agents":
#     print(f"Notebook path is already the root path: {Path('').absolute()}")
# else:
#     os.chdir(Path("").absolute().parent.parent)
#     print(f"The notebook path has been set to: {Path('').absolute()}")

load_dotenv(verbose=True)


# --- SHARED TOOLS ---
local_db = Path(DB_PATH)
shared_code_interpreter = CodeInterpreter(
    # template_name="q1sg157kmhnqbfjth0ue",
    template_name="lobsuu8phhb16r4r04yr", 
    local_files=[local_db] if local_db.exists() else []
)

# confirm that I can access the E2B template
result = await shared_code_interpreter.run_code( # type: ignore
    code="""
from pathlib import Path

data_path = Path("/data")
for item in data_path.iterdir():
    print(item)
""",
)


get_schema = """
import sqlite3

def get_full_schema(db_file):
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    # Fetch all user-defined table names
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
    tables = cursor.fetchall()

    for (table_name,) in tables:
        print("Table: " + table_name)
        # Get column details for each table
        cursor.execute("PRAGMA table_info('" + table_name + "');")
        for col in cursor.fetchall():
            print(col)
    conn.close()

get_full_schema(db_file="/data/data.db")
"""

get_fraud = """
import sqlite3

def get_fraud(db_file: str):
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    # Fetch all user-defined table names
    cursor.execute("SELECT * FROM fraud_labels WHERE fraud = 'Yes' LIMIT 50")
    res = cursor.fetchall()
    for row in res:
        print(row)

get_fraud(db_file="/data/data.db")
"""

get_transaction = """
import sqlite3

def get_transaction(db_file: str, txn_id: int):
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    # Fetch all user-defined table names
    cursor.execute("SELECT * FROM transactions WHERE transaction_id = " + str(txn_id))
    res = cursor.fetchall()
    for row in res:
        print(row)

get_transaction(db_file="/data/data.db", txn_id={txn_id})
"""


        
result = await shared_code_interpreter.run_code(code=get_schema) # type: ignore

result = await shared_code_interpreter.run_code(code=get_fraud) # type: ignore

result = await shared_code_interpreter.run_code(code=get_transaction.format(txn_id=17476304)) # type: ignore


schema = [
    "Table: transactions",
    "(0, \'transaction_id\', \'INTEGER\', 0, None, 0)",
    "(1, \'date\', \'TEXT\', 0, None, 0)",
    "(2, \'client_id\', \'INTEGER\', 0, None, 0)",
    "(3, \'card_id\', \'INTEGER\', 0, None, 0)",
    "(4, \'amount\', \'TEXT\', 0, None, 0)",
    "(5, \'use_chip\', \'TEXT\', 0, None, 0)",
    "(6, \'merchant_id\', \'INTEGER\', 0, None, 0)",
    "(7, \'merchant_city\', \'TEXT\', 0, None, 0)",
    "(8, \'merchant_state\', \'TEXT\', 0, None, 0)",
    "(9, \'zip\', \'REAL\', 0, None, 0)",
    "(10, \'mcc\', \'INTEGER\', 0, None, 0)",
    "(11, \'errors\', \'TEXT\', 0, None, 0)",

    "Table: cards",
    "(0, \'card_id\', \'INTEGER\', 0, None, 0)",
    "(1, \'client_id\', \'INTEGER\', 0, None, 0)",
    "(2, \'card_brand\', \'TEXT\', 0, None, 0)",
    "(3, \'card_type\', \'TEXT\', 0, None, 0)",
    "(4, \'card_number\', \'INTEGER\', 0, None, 0)",
    "(5, \'expires\', \'TEXT\', 0, None, 0)",
    "(6, \'cvv\', \'INTEGER\', 0, None, 0)",
    "(7, \'has_chip\', \'TEXT\', 0, None, 0)",
    "(8, \'num_cards_issued\', \'INTEGER\', 0, None, 0)",
    "(9, \'credit_limit\', \'TEXT\', 0, None, 0)",
    "(10, \'acct_open_date\', \'TEXT\', 0, None, 0)",
    "(11, \'year_pin_last_changed\', \'INTEGER\', 0, None, 0)",
    "(12, \'card_on_dark_web\', \'TEXT\', 0, None, 0)",

    "Table: users",
    "(0, \'client_id\', \'INTEGER\', 0, None, 0)",
    "(1, \'current_age\', \'INTEGER\', 0, None, 0)",
    "(2, \'retirement_age\', \'INTEGER\', 0, None, 0)",
    "(3, \'birth_year\', \'INTEGER\', 0, None, 0)",
    "(4, \'birth_month\', \'INTEGER\', 0, None, 0)",
    "(5, \'gender\', \'TEXT\', 0, None, 0)",
    "(6, \'address\', \'TEXT\', 0, None, 0)",
    "(7, \'latitude\', \'REAL\', 0, None, 0)",
    "(8, \'longitude\', \'REAL\', 0, None, 0)",
    "(9, \'per_capita_income\', \'TEXT\', 0, None, 0)",
    "(10, \'yearly_income\', \'TEXT\', 0, None, 0)",
    "(11, \'total_debt\', \'TEXT\', 0, None, 0)",
    "(12, \'credit_score\', \'INTEGER\', 0, None, 0)",
    "(13, \'num_credit_cards\', \'INTEGER\', 0, None, 0)",

    "Table: fraud_labels",
    "(0, \'transaction_id\', \'INTEGER\', 0, None, 0)",
    "(1, \'fraud\', \'TEXT\', 0, None, 0)",

    "Table: mcc_codes",
    "(0, \'mcc\', \'INTEGER\', 0, None, 0)",
    "(1, \'mcc_description\', \'TEXT\', 0, None, 0)"
]


fraud_no = [
    (9316588, "No"),
    (12478022, "No"),
    (19526714, "No"),
    (13224888, "No"),
    (13749094, "No"),
    (21419778, "No"),
    (11644547, "No"),
    (18936727, "No"),
    (17126661, "No"),
    (18790248, "No"),
    (20143410, "No"),
    (17681877, "No"),
]

fraud_yes = [
    (16247457, "Yes"),
    (10751648, "Yes"),
    (18379895, "Yes"),
    (16954360, "Yes"),
    (21729902, "Yes"),
    (7804515, "Yes"),
    (8160719, "Yes"),
    (8299682, "Yes"),
    (7760583, "Yes"),
    (16500412, "Yes"),
    (21412126, "Yes"),
    (7849591, "Yes"),
    (7803991, "Yes"),
    (8049815, "Yes"),
    (16270866, "Yes"),
    (16308550, "Yes"),
    (11416577, "Yes"),
    (13597072, "Yes"),
    (13803632, "Yes"),
    (7959875, "Yes"),
]



txn_fraud_1 = "(13803632, \'2014-01-01 23:38:00\', 615, 5479, \'$-355.00\', \'Online Transaction\', 59474, \'ONLINE\', None, None, 3722, None)"



# txn_fraud_1 = "(16247457, \'2015-06-17 10:03:00\', 780, 6023, \'$75.34\', \'Online Transaction\', 27092, \'ONLINE\', None, None, 4829, None)"
# txn_fraud_2 = "(10751648, \'2012-02-18 16:57:00\', 909, 155, \'$0.53\', \'Online Transaction\', 86959, \'ONLINE\', None, None, 5311, None)"
# txn_no_fraud_1 = "(16438591, \'2015-07-28 06:33:00\', 1357, 4611, \'$1.38\', \'Swipe Transaction\', 83480, \'Tacoma\', \'WA\', 98404.0, 9402, None)"
# txn_no_fraud_2 = "(17476304, \'2016-03-07 00:01:00\', 402, 2536, \'$210.24\', \'Online Transaction\', 96529, \'ONLINE\', None, None, 4899, None)"


# manually build the cases
case_tp = CaseRecord(
    input=CaseFile(
        case_id="example_01",
        seed_transaction_id="16247457",
        seed_timestamp="2015-06-17 10:03:00",
        window_start="2013-06-17 10:03:00",
        trigger_label=FraudPattern.FRAUD_TYPE_1,  # high signal
    ),
    expected_output=GroundTruth(
        is_fraud=True,
        # pattern_type=FraudPattern.FRAUD_TYPE_1,
        # pattern_description="unknown.",
        # attempt_transaction_ids="txn-abc,txn-def,txn-ghi",
    ),
)

case_fn = CaseRecord(
    input=CaseFile(
        case_id="example_02",
        seed_transaction_id="10751648",
        seed_timestamp="2012-02-18 16:57:00",
        window_start="2010-02-18 16:57:00",
        trigger_label="QA_SAMPLE",  # low-signal: gives no hint about fraud
    ),
    expected_output=GroundTruth(
        is_fraud=True,
        # pattern_type=FraudPattern.FRAUD_TYPE_1,
        # pattern_description="unknown.",
        # attempt_transaction_ids="txn-abc,txn-def,txn-ghi",
    ),
)

case_fp = CaseRecord(
    input=CaseFile(
        case_id="example_03",
        seed_transaction_id="16438591",
        seed_timestamp="2015-07-28 06:33:00",
        window_start="2013-07-28 06:33:00",
        trigger_label="LAW_ENFORCEMENT_REFERRAL",  # high signal
    ),
    expected_output=GroundTruth(
        is_fraud=False,
        # pattern_type=FraudPattern.NONE,
        # pattern_description="Normal transaction",
        # attempt_transaction_ids="txn-abc,txn-def,txn-ghi",
    ),
)

case_tn = CaseRecord(
    input=CaseFile(
        case_id="example_04",
        seed_transaction_id="17476304",
        seed_timestamp="2016-03-07 00:01:00",
        window_start="2014-03-07 00:01:00",
        trigger_label="QA_SAMPLE",  # low-signal: gives no hint about fraud
    ),
    expected_output=GroundTruth(
        is_fraud=False,
        # pattern_type=FraudPattern.NONE,
        # pattern_description="Normal transaction",
        # attempt_transaction_ids="txn-abc,txn-def,txn-ghi",
    ),
)

# save cases
cases = [case_tp, case_fn, case_fp, case_tn]
with CASES_PATH.open("w", encoding="utf-8") as f:
    for record in cases:
        f.write(record.model_dump_json() + "\n")

