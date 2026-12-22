import pandas as pd
import numpy as np
from pathlib import Path

# Configuration

rng = np.random.default_rng(200)

project_dir = Path(__file__).resolve().parent.parent

reference_dir = project_dir / "data" / "generation_reference_data"

print("Project directory:", project_dir)
print("Reference directory:", reference_dir)

# 1. Reading the existing event table ( Transacation Table )

transactions = pd.read_csv(
    reference_dir / "transactions.csv"
)

# Convert timestamp using the known CSV format

transactions["transaction_timestamp"] = pd.to_datetime(
    transactions["transaction_timestamp"],
    format="%Y-%m-%d %H:%M:%S",
    errors="raise"
)
print("Transactions loaded:", transactions.shape)

# 2. Validate the transaction data before using it

required_columns = [
    "transaction_id",
    "transaction_timestamp",
    "amount",
    "currency",
    "transaction_status"
]

missing_columns = [
    col for col in required_columns
    if col not in transactions.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required transaction columns: {missing_columns}"
    )

if transactions["transaction_id"].isna().any():
    raise ValueError("Transaction IDs contain missing values.")

if not transactions["transaction_id"].is_unique:
    raise ValueError("Transaction IDs are not unique.")

if transactions["transaction_timestamp"].isna().any():
    raise ValueError("Transaction timestamps contain missing values.")

if (transactions["amount"] <= 0).any():
    raise ValueError("Transaction amounts must be positive.")


# 3. Select eligible transactions for chargebacks (e.g., only completed transactions)

now = pd.Timestamp.now().floor("s")

eligible_transactions = transactions[
    (transactions["transaction_status"] == "Completed")
    & (
        transactions["transaction_timestamp"]
        <= now - pd.Timedelta(days=90)
    )
].copy()

# Keep transactions with a valid timestamp and amount.
eligible_transactions = eligible_transactions.dropna(
    subset=["transaction_timestamp", "amount"]
)

if eligible_transactions.empty:
    raise ValueError(
        "No eligible completed transactions found."
    )

print("Eligible transactions:", len(eligible_transactions))

# 4. Transactions that will receive chargebacks

# Assumption only 3% of eligible transactions will have chargebacks and will have at least one chargeback case

chargeback_rate = 0.03

n_selected_transactions = max(
    1,
    int(round(len(eligible_transactions) * chargeback_rate))
)

n_selected_transactions = min(
    n_selected_transactions,
    len(eligible_transactions)
)

selected_transactions = eligible_transactions.sample(
    n=n_selected_transactions,
    replace=False,
    random_state=200
).reset_index(drop=True)

print(
    "Transactions selected for chargebacks:",
    len(selected_transactions)
)

# 5. Generate chargeback data

chargeback_records = []

chargeback_counter = 1

for _, transaction in selected_transactions.iterrows():

    transaction_id = transaction["transaction_id"]

    transaction_timestamp = transaction["transaction_timestamp"]

    transaction_amount = round(float(transaction["amount"]), 2)

    currency = transaction["currency"]

    # Number of separate chargeback cases:
    # Either one or two for a selected transaction.

    n_cases = int(rng.integers(1, 3))

    # Convert transaction amount into integer pence/cents.
    # This avoids floating-point splitting problems.

    original_amount_cents = int(round(transaction_amount * 100))

    if original_amount_cents < n_cases:
        n_cases = 1

    # Total disputed amount is between 10% and 100%
    # of the original transaction amount.

    min_dispute_cents = max(
        n_cases,
        int(round(original_amount_cents * 0.10))
    )

    total_dispute_cents = int(
        rng.integers(
            min_dispute_cents,
            original_amount_cents + 1
        )
    )

    # Split the disputed amount across the cases.
    # For two cases, each receives a positive amount.

    if n_cases == 1:
        case_amounts_cents = [total_dispute_cents]

    else:
        first_case_cents = int(
            rng.integers(1, total_dispute_cents)
        )

        second_case_cents = (
            total_dispute_cents - first_case_cents
        )

        case_amounts_cents = [
            first_case_cents,
            second_case_cents
        ]

    # Available time between transaction and current date.
    available_seconds = int(
        (now - transaction_timestamp).total_seconds()
    )

    # Maximum simulated delay is 90 days,
    # but never later than the current timestamp.

    max_delay_seconds = min(
        90 * 24 * 60 * 60,
        available_seconds
    )

    for case_amount_cents in case_amounts_cents:

        # Generate a chargeback timestamp after
        # the original transaction timestamp.

        delay_seconds = int(
            rng.integers(1, max_delay_seconds + 1)
        )

        chargeback_timestamp = (
            transaction_timestamp
            + pd.Timedelta(seconds=delay_seconds)
        )

        chargeback_amount = round(
            case_amount_cents / 100,
            2
        )

        chargeback_status = rng.choice(
            ["Open", "Under Review", "Accepted", "Represented", "Won", "Lost"],
            p=[0.15, 0.20, 0.15, 0.15, 0.15, 0.20]
        )

        reason_code = rng.choice(
            [
                "Fraudulent",
                "Product Not Received",
                "Duplicate Processing",
                "Credit Not Processed",
                "Unrecognised Transaction"
            ]
        )

        chargeback_records.append({
            "chargeback_id": f"CB{chargeback_counter:06d}",
            "transaction_id": transaction_id,
            "chargeback_timestamp": chargeback_timestamp,
            "chargeback_amount": chargeback_amount,
            "currency": currency,
            "chargeback_status": chargeback_status,
            "reason_code": reason_code
        })

        chargeback_counter += 1


# 6. Create the chargebacks DataFrame

chargebacks = pd.DataFrame(chargeback_records)

if chargebacks.empty:
    raise ValueError("No chargeback records were generated.")

# 7. Validate the generated chargebacks data

# Check 1: Chargeback IDs must be unique.

assert chargebacks["chargeback_id"].is_unique


# Check 2: Every transaction ID must exist
# in the original transactions table.

assert chargebacks["transaction_id"].isin(
    transactions["transaction_id"]
).all()


# Check 3: Only completed transactions
# can have chargebacks in this model.

completed_transaction_ids = set(
    transactions.loc[
        transactions["transaction_status"] == "Completed",
        "transaction_id"
    ]
)

assert chargebacks["transaction_id"].isin(
    completed_transaction_ids
).all()


# Check 4: Chargeback timestamps must be
# later than their transaction timestamps.

timestamp_check = chargebacks.merge(
    transactions[
        ["transaction_id", "transaction_timestamp"]
    ],
    on="transaction_id",
    how="left",
    validate="many_to_one"
)

assert (
    timestamp_check["chargeback_timestamp"]
    > timestamp_check["transaction_timestamp"]
).all()


# Check 5: Chargeback timestamps must not be in the future.

assert (
    chargebacks["chargeback_timestamp"] <= now
).all()


# Check 6: Chargeback amounts must be positive.

assert (chargebacks["chargeback_amount"] > 0).all()


# Check 7: Total chargeback amount per transaction
# must not exceed the original transaction amount.

chargeback_totals = (
    chargebacks.groupby("transaction_id")["chargeback_amount"]
    .sum()
    .reset_index()
)

transaction_amounts = transactions[
    ["transaction_id", "amount"]
]

amount_check = chargeback_totals.merge(
    transaction_amounts,
    on="transaction_id",
    how="left",
    validate="one_to_one"
)

assert (
    amount_check["chargeback_amount"]
    <= amount_check["amount"] + 0.001
).all()


# 8. Save the generated chargebacks data


chargebacks.to_csv(
    reference_dir / "chargebacks.csv",
    index=False
)

# 9. Display Results

print("\nChargeback generation successful!")

print("Rows:", len(chargebacks))

print(
    "Unique transactions with chargebacks:",
    chargebacks["transaction_id"].nunique()
)

print(
    "Transactions with multiple chargeback cases:",
    (
        chargebacks.groupby("transaction_id").size() > 1
    ).sum()
)

print("\nMissing values:")
print(chargebacks.isna().sum())

print("\nChargeback preview:")
print(chargebacks.head())

print("\nChargeback status distribution:")
print(chargebacks["chargeback_status"].value_counts())

print("\nSaved to:")
print(reference_dir / "chargebacks.csv")