import pandas as pd
import numpy as np
from pathlib import Path

# Configuration
 
rng = np.random.default_rng(100)

project_dir = Path(__file__).resolve().parent.parent

reference_dir = project_dir / "data" / "generation_reference_data"

print("Project directory:", project_dir)
print("Reference directory:", reference_dir)
print("Reference directory exists:", reference_dir.exists())


# 1. Read the reference data

customers = pd.read_csv(reference_dir / "customers.csv",
                        parse_dates=["signup_date"])

merchants = pd.read_csv(reference_dir / "merchants.csv")

# 2.Generate Transactions data

n_transactions = 15000

# Generate transaction ids

transaction_ids = [f"TXN{i:08d}" 
                   for i in range(1, n_transactions + 1)]

# 3. Select existing customer and merchant ids
# Customer transaction-frequency weights

segment_weights = {
    "Standard": 1.0,
    "Premium": 1.5,
    "Business": 2.0
}

# Assign a weight to each customer based on their segment

customer_weights = customers["customer_segment"].map(
    segment_weights
)

# Convert weights into probabilities

customer_probabilities = (
    customer_weights / customer_weights.sum()
)

# Randomly select customers for transactions

customer_indices = rng.choice(
    len(customers),
    size=n_transactions,
    replace=True,
    p=customer_probabilities
)

selected_customer = customers.iloc[
    customer_indices
].reset_index(drop=True)



# Merchants

merchant_indices = rng.integers(
    0, len(merchants), size=n_transactions
)

selected_merchant = merchants.iloc[merchant_indices].reset_index(drop=True)


# 4. Generate timstamps for transactions

signup_dates = selected_customer[
    "signup_date"].to_numpy(dtype = 'datetime64[ns]')

# Dynamic cutoff (End of today's date)

end_date = (
    np.
datetime64('today', 'D') 
+ np.timedelta64(1, 'D')
- np.timedelta64(1, 's')
)

# Calculate available seconds from signup date to cutoff date (end date)

available_seconds = (
    (end_date - signup_dates)
    / np.timedelta64(1, "s")
).astype("int64")


# Validate signup dates

if (available_seconds < 0).any():
    raise ValueError(
        "Customers have signup dates after the transaction cutoff date. Please check the data."

    )

# Generate random transactio  times

random_seconds = np.array([
    rng.integers(0, seconds + 1) 
    for seconds in available_seconds
])

# Create transaction timestamps 

transaction_timestamps = pd.to_datetime(
    
    signup_dates + random_seconds.astype("timedelta64[s]")
)


# 5. Generate transaction amounts

amounts = np.round(
    rng.lognormal(
        mean=3.5,
        sigma=0.8,
        size=n_transactions
    ),
    2
)


# 6. Generate Currency

currencies = np.full(n_transactions, "GBP")

# 7. Generate Payment Methods

payment_methods = rng.choice(
    ["Card", "PayPal", "Bank Transfer", "Digital Wallet"],
    size=n_transactions,
    p=[0.60, 0.20, 0.10, 0.10]
)

# 7. Generate Transaction Status

transaction_statuses = rng.choice(
    ["Completed", "Pending", "Failed", "Reversed", "Cancelled"],
    size=n_transactions,
    p=[0.75, 0.08, 0.08, 0.04, 0.05]
)


# 8. Generate device IDs

n_devices = 5000

device_ids = [
    f"DEV{i:05d}" for i in rng.integers(
        1,
        n_devices + 1,
        size=n_transactions
    )
]



# 9. Generate settlement references
# Completed transactions receive a settlement reference.
settlement_references = np.where(
    transaction_statuses == "Completed",
    [
        f"SET{i:08d}"
        for i in range(1, n_transactions + 1)
    ],
    None
)

# 11. Create the transactions DataFrame

transactions = pd.DataFrame({
    "transaction_id": transaction_ids,
    "customer_id": selected_customer["customer_id"],
    "merchant_id": selected_merchant["merchant_id"],
    "transaction_timestamp": transaction_timestamps,
    "amount": amounts,
    "currency": currencies,
    "payment_method": payment_methods,
    "transaction_status": transaction_statuses,
    "country": selected_merchant["country"],
    "device_id": device_ids,
    "settlement_reference": settlement_references
})

# 12. Validate the generated transactions data

assert transactions["transaction_id"].is_unique

assert transactions["customer_id"].isin(
    customers["customer_id"]
).all()

assert transactions["merchant_id"].isin(
    merchants["merchant_id"]
).all()

assert (transactions["amount"] > 0).all()

# Timestamp must be a datetime type

assert pd.api.types.is_datetime64_any_dtype(
    transactions["transaction_timestamp"]
), "Transaction timestamp is not a datetime type."


# Timestamp must not contain missing values

assert transactions["transaction_timestamp"].notna().all(), (
    "Transaction timestamps contain missing values."
)

# Transactions must not exceed the cutoff date

assert (
    transactions["transaction_timestamp"]
    <= pd.Timestamp(end_date)
).all(), "Transaction timestamps exceed the cutoff date."

# Transactions must occur after customer signup
assert (
    transactions["transaction_timestamp"].to_numpy()
    >= signup_dates
).all(), "Transaction timestamps are before signup dates."

assert (transactions["currency"] == "GBP").all()

# 13. Save the generated transactions data


reference_dir.mkdir(parents=True, exist_ok=True)


transactions.to_csv(
    reference_dir / "transactions.csv",
    index=False,
    date_format="%Y-%m-%d %H:%M:%S"
)

# Data Validation

# Count transactions by customer segment

customer_activity = (
    transactions["customer_id"]
    .value_counts()
    .rename("transaction_count")
    .rename_axis("customer_id")
    .reset_index()
)

customer_summary = customers.merge(
    customer_activity,
    on="customer_id",
    how="left",
    validate="one_to_one"
)

customer_summary["transaction_count"] = (
    customer_summary["transaction_count"].fillna(0)
)

print("\nAverage transactions per customer:")

print(
    customer_summary.groupby("customer_segment")[
        "transaction_count"
    ].mean().round(2)
)

# 14. Results

print("Transaction generation successful!")
print("Rows:", len(transactions))
print("Columns:", len(transactions.columns))
print("Unique customers:", transactions["customer_id"].nunique())
print("Unique merchants:", transactions["merchant_id"].nunique())
print("Missing values:\n", transactions.isna().sum())
print("\nPreview:\n", transactions.head())
print("\nData types:\n", transactions.dtypes)