# Fintech-Payments-Chargeback-Risk-Analytics
# FinTech Transaction Monitoring & Chargeback Risk Analytics

## Project overview

Payment teams need more than a report showing how many transactions succeeded or failed. They need reliable data, clear performance measures and analysis that helps them understand where operational issues may be occurring.

This project explores an end-to-end analytical approach to fintech transaction monitoring. It brings together data quality checks, payment performance analysis, chargeback investigation, statistical analysis and a baseline machine learning workflow. The aim is to turn transaction-level information into structured, explainable findings that can support operational reporting and help teams decide where further investigation is worthwhile.

## Business questions

- How reliable is the transaction data used for reporting?
- What proportion of payments are completed, failed, pending, cancelled or reversed?
- How do payment failures vary by payment method, merchant category and time period?
- How frequently do completed transactions result in chargebacks, and what does the dispute information tell us?
- Do transaction amount, customer tenure or categorical characteristics show meaningful associations with chargebacks?
- Can a classification model identify potentially higher-risk transactions, and how should its performance be assessed when chargebacks are relatively rare?

## How I approached the problem

### 1. Establishing trusted analytical data

I started by checking the structure and consistency of transaction records. This included reviewing transaction identifiers, missing values, invalid amounts, categories, timestamps and payment statuses. I then considered the grain of each dataset and the relationships between transactions and chargeback records.

A key part of the work was ensuring that transaction-level reporting remained at transaction grain. Chargeback records were aggregated to the transaction level before being combined with transaction information, helping avoid duplicated transaction rows and inflated totals when a transaction had multiple dispute cases.

### 2. Understanding payment performance

I analysed transaction volumes and values by payment status, payment method, merchant category and time period. I used measures such as completed and failed transaction counts, failure rates, transaction values and average failed-payment amount to distinguish volume from performance.

For example, the analysis showed that Bank Transfer had the highest payment failure rate (11.98%), while Card contributed the largest number of failed transactions (729). This distinction matters operationally: the payment method with the highest rate is not necessarily the one creating the greatest number of failed attempts. Monthly failure rates also fluctuated, so I considered rates alongside transaction volumes rather than relying on counts alone.

### 3. Investigating chargebacks

I examined the number of chargeback cases and the number of distinct transactions associated with them, as these are not interchangeable measures. The analysis identified 419 chargeback cases across 275 distinct completed transactions, representing approximately 3% of 9,170 eligible completed transactions.

I compared chargeback rates across payment methods and merchant categories, and reviewed dispute reasons and disputed values. I also distinguished the number of cases from the number of affected transactions to avoid overstating the scale of the issue.

### 4. Applying statistical analysis

I used descriptive statistics and visualisations to understand transaction amount and customer-tenure distributions. I compared chargeback and non-chargeback groups, then used Welch's independent t-test to assess differences in their mean transaction amount and customer tenure.

For associations, I used Pearson and Spearman correlation for numerical variables, point-biserial correlation for numerical features against the binary chargeback indicator, and Cramér's V for categorical variables.

The observed group differences were small, and the tests did not provide sufficient evidence of differences in the population means. The association measures were also close to zero. I treated these as findings rather than turning small descriptive differences into unsupported risk claims.

### 5. Exploring machine learning

I developed a baseline Logistic Regression classification pipeline using transaction amount, customer tenure, payment method, merchant category, risk segment, customer segment and customer status. The workflow included median imputation and standardisation for numerical features, most-frequent imputation and one-hot encoding for categorical features, and class weighting to account for the low proportion of chargeback records.

I evaluated the model using a confusion matrix, precision, recall, F1-score, Average Precision and ROC-AUC rather than relying on accuracy alone. The model identified some chargeback cases, but its low precision and near-random ROC-AUC showed that the available features did not provide strong predictive separation. This helped establish an important analytical principle: a model should be judged by its ability to support the business decision, not simply by whether it can be trained.

## Skills demonstrated

- **Python:** pandas, NumPy, SciPy, scikit-learn, Matplotlib and Seaborn
- **Data analysis:** data validation, data cleaning, aggregation, exploratory analysis and KPI calculation
- **SQL and data modelling concepts:** dataset grain, joins, cardinality and aggregation
- **Statistics:** descriptive statistics, distribution analysis, Welch's t-test, correlation and association measures
- **Machine learning:** feature engineering, preprocessing pipelines, Logistic Regression, class imbalance and classification evaluation
- **Business communication:** translating analysis into operational observations, explaining limitations and identifying areas for further investigation

## Business value and learning

This project reflects the way I approach analytical work: first establish whether the data can be trusted, then define meaningful measures, investigate patterns in context and communicate what the evidence does—and does not—support. It strengthened my ability to move from raw operational records to structured analysis, explain why a metric matters and assess whether a proposed predictive approach is useful.

The resulting framework provides a foundation for payment operations reporting and further investigation. In a live fintech environment, the next step would be to validate the measures with business stakeholders, incorporate richer historical and behavioural signals where available, and evaluate any risk model against time-based holdout data and operational costs.

## Repository structure

- `01_Payment_performance.ipynb` — payment operations and performance analysis
- `02_Chargebacks_performance.ipynb` — dispute and chargeback analysis
- `04_Statistics_analysis_modelling.ipynb` — statistical investigation and feature analysis
- `05_chargeback_risk_ml.ipynb` — baseline classification workflow
