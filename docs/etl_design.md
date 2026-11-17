# ETL Pipeline Design & Implementation Documentation

**Project:** PerfectPetClub — Customer Churn Prediction  
**Author / Team Leader:** Fenil Patel (`fenilpatel5211@gmail.com`)  
**Pipeline Location:** `src/etl/`  
**Execution Notebook:** `notebooks/ETL_pipeline.ipynb`  
**Target Output:** `output/cleaned/churn_dataset.parquet`  
**Test Suite:** `tests/test_extract.py`, `tests/test_transform.py`, `tests/test_validate.py`, `tests/test_load.py` (102 tests passed)

---

## 1. Executive Architecture

The ETL pipeline transforms disparate transactional, relational, web traffic, and survey data into a single, clean, analytics-ready analytical dataset with **exactly one row per customer**.

```text
[ Raw Data Sources ]
  ├── PerfectPetClub.db (SQLite: 9 tables)
  ├── PerfectPetClub_CRM_report.csv (7,585 rows)
  ├── PerfectPetClub_server_log.csv (67,249 rows, ~12MB)
  └── PerfectPetClub_survey.csv (221 rows)
          │
          ▼
    [ 1. EXTRACT ] ─── src/etl/extract.py
          │            Loads DB tables and CSVs without in-place mutation
          ▼
   [ 2. TRANSFORM ] ── src/etl/transform.py
          │            - Standardises typos & formats (Platform brackets, datetimes)
          │            - Enforces pence-to-pound conversions (£)
          │            - Scrubs PII / GDPR columns (Name, Email, Passwords, Address, IP)
          │            - Aggregates multi-row events into customer-level metrics
          │            - Left-joins on canonical customer_id
          ▼
   [ 3. VALIDATE ] ─── src/etl/validate.py
          │            9 gatekeeper checks (Nulls, Schema, Types, Ranges, PII absence)
          ▼
     [ 4. LOAD ] ───── src/etl/load.py
                       Saves output/cleaned/churn_dataset.parquet (Snappy compressed)
                       Round-trip read-back validation
```

---

## 2. Ingested Data Sources

| Source | Structure / Size | Key Content | Initial Data Issues |
|---|---|---|---|
| **`PerfectPetClub.db`** | SQLite relational DB (9 tables) | Customer profiles, subscriptions, payments, sales, line items, reviews. | Prices and amounts stored in integer pence (e.g. 1199 = £11.99). PII in `customer` table. |
| **`PerfectPetClub_CRM_report.csv`** | CSV (7,585 rows × 4 cols) | Support ticket queries and complaints. | Column name typo (`recieved_datatime`), platform stored as stringified list (`"['e-mail']"`). |
| **`PerfectPetClub_server_log.csv`** | CSV (67,249 rows × 5 cols, ~12MB) | Web session events and user agents. | Raw customer emails in `login`, raw IP addresses in `ip` (PII). |
| **`PerfectPetClub_survey.csv`** | CSV (221 rows × 5 cols) | NPS score, satisfaction, reported income. | Identified only by `email` rather than `customer_id`. |

---

## 3. Detailed Component Breakdown

### 3.1 Extract (`src/etl/extract.py`)
Responsible for reading raw assets safely without side effects:
- `extract_db()`: Connects to SQLite and reads all 9 operational tables (`customer`, `payment`, `product`, `product_category`, `product_review`, `sale`, `sale_product`, `subscription`, `subscription_type`).
- `extract_crm()`, `extract_server_log()`, `extract_survey()`: Ingests CSV files into pandas DataFrames and logs row counts.

### 3.2 Transform (`src/etl/transform.py`)
Encapsulates all cleaning, anonymization, and aggregation logic:

1. **Typo and Syntax Sanitisation:**
   - Renames `recieved_datatime` → `received_datetime`.
   - Parses `platform` string lists: `re.sub(r"^\[\'(.+)\'\]$", r"\1", ...)` transforms `"['e-mail']"` to `"e-mail"`.
2. **Device Categorisation:**
   - `_parse_device_type(user_agent)` inspects raw HTTP user-agents and categorises them into clean buckets: `Mobile`, `Desktop`, `Tablet`, `Bot`, or `Other`.
3. **GDPR / Privacy Scrubbing:**
   - Resolves `login` and `email` to `customer_id` via a lookup on `customer.email`.
   - Strips all PII columns: `name`, `email`, `password_hash`, `address_line_1`, `address_line_2`, `postcode`, and `ip`.
4. **Currency Standardization:**
   - Divides `payment.amount` and `product.price` by `100.0` to convert pence into pounds sterling (`amount_gbp`, `price_gbp`).
5. **Feature Engineering & Aggregation:**
   - **Sales & Payments:** Aggregates `total_spend_gbp` (sum) and `num_purchases` (count) per customer.
   - **Order Delivery:** Identifies orders where `delivered_date` is `NaT` despite having an `expected_date` (`num_undelivered_orders`).
   - **Reviews:** Calculates `avg_star_rating` and `num_reviews`.
   - **CRM Support:** Breaks down tickets by communication channel (`num_email_contacts`, `num_livechat_contacts`, `num_telephone_contacts`) and counts `num_complaints`.
   - **Web Activity:** Computes total `num_sessions` and monthly frequency `logins_per_month`.
   - **Subscription Tenure & Churn Label:** Computes `tenure_days` (`end_date - start_date`) and derives the target variable `churn_label = (auto_renew == 0).astype(int)`.
6. **Left Join & Imputation:**
   - Joins all aggregated metrics onto the base 221-customer table.
   - Fills missing values with `0` for customers who had zero support tickets, reviews, or undelivered orders.

### 3.3 Validate (`src/etl/validate.py`)
Enforces **9 automated quality gate checks** via `run_all_checks(df)`:
1. `check_no_duplicate_customer_ids`: Confirms all 221 customer IDs are strictly unique.
2. `check_minimum_row_count`: Guarantees row count $\ge 200$.
3. `check_no_nulls_in_required_columns`: Asserts keys (`customer_id`, `subscription_id`, `auto_renew`, `county`) are non-null.
4. `check_no_pii_columns`: Confirms no GDPR-sensitive columns exist in the analytical dataset.
5. `check_schema`: Validates that all 27 required analytical columns are present.
6. `check_dtypes`: Confirms expected data types (integers, floats, datetimes, strings).
7. `check_value_ranges`: Validates numeric boundaries (e.g. ratings within `[0, 5]`, survey scores within `[0, 10]`, spend $\ge 0$).
8. `check_key_matches`: Verifies 100% relational integrity between customers and subscriptions.
9. `check_churn_label`: Ensures the target label is strictly binary (`0` or `1`).

### 3.4 Load (`src/etl/load.py`)
- Writes the validated DataFrame to `output/cleaned/churn_dataset.parquet` using the `pyarrow` engine.
- Re-loads the Parquet file and asserts that schema, columns, and dimensions match identically.

---

## 4. Final Analytical Dataset Schema

**File:** `output/cleaned/churn_dataset.parquet`  
**Dimensions:** 221 rows × 27 columns  
**Target Class Balance:** 86 Churned (38.9%) / 135 Retained (61.1%)

| Column Name | Type | Description |
|---|---|---|
| `customer_id` | `int64` | Canonical primary key (1–221). |
| `county` | `string` | Anonymised broad UK geographic county. |
| `subscription_id` | `int64` | Foreign key referencing subscription record. |
| `subscription_type_name` | `string` | Plan tier (`Premium`, `Basic`, `SuperSaver`). |
| `start_date` | `datetime64` | Subscription activation timestamp. |
| `end_date` | `datetime64` | Subscription expiry or renewal timestamp. |
| `auto_renew` | `int64` | Raw business flag (1 = renewed, 0 = canceled). |
| `tenure_days` | `int64` | Total subscription duration in days. |
| **`churn_label`** | **`int64`** | **Target variable (1 = Churned, 0 = Retained).** |
| `num_purchases` | `int64` | Total completed orders. |
| `total_spend_gbp` | `float64` | Cumulative customer spend in pounds (£). |
| `num_items_ordered` | `int64` | Total item units purchased across all orders. |
| `num_undelivered_orders` | `float64` | Count of undelivered / missed shipments. |
| `avg_star_rating` | `float64` | Average product review rating (0.0 if no reviews). |
| `num_reviews` | `float64` | Number of product reviews written. |
| `num_crm_interactions` | `float64` | Total customer support tickets. |
| `num_complaints` | `float64` | Count of tickets classified as complaints. |
| `num_email_contacts` | `float64` | Support tickets submitted via email. |
| `num_livechat_contacts` | `float64` | Support tickets submitted via live-chat. |
| `num_telephone_contacts`| `float64` | Support tickets submitted via telephone. |
| `num_sessions` | `int64` | Total web portal login sessions. |
| `logins_per_month` | `float64` | Average portal sessions per active month. |
| `main_device` | `string` | Primary user-agent device category (`Mobile`, `Desktop`, etc.). |
| `reported_income` | `string` | Self-reported income band from survey (e.g. `26k-30k`). |
| `nps_recommend` | `int64` | Net Promoter Score (0 to 10). |
| `satisfaction_score` | `int64` | Service satisfaction rating (0 to 10). |
| `online_comparison_freq`| `int64` | Online shopping price comparison frequency (0 to 10). |

---

## 5. Automated Verification & Testing

The pipeline is verified by **102 automated tests** in `tests/`:

- `tests/test_extract.py` (17 tests): Verifies database connection, table row counts, and CSV schema structures.
- `tests/test_transform.py` (71 tests): Unit-tests every transformation function in isolation using synthetic DataFrames (pence conversion, typo renaming, regex platform stripping, device parsing, PII removal).
- `tests/test_validate.py` (10 tests): Confirms that corrupt datasets correctly trigger `ValueError` across all 9 validation checks.
- `tests/test_load.py` (3 tests): Verifies Parquet read/write roundtrip and runs an end-to-end pipeline execution test.
- `tests/test_placeholder.py` (1 test): Sanity check for project root resolution.

```bash
$ venv/Scripts/python -m pytest
======================= 102 passed, 4 warnings in 2.15s =======================
```
