# Data Dictionary

## Raw CSV files

| File | Column | Type | Meaning |
| --- | --- | --- | --- |
| PerfectPetClub_CRM_report.csv | customer_id | int | Customer identifier |
| PerfectPetClub_CRM_report.csv | recieved_datatime | text | When the contact was received (spelling as in source) |
| PerfectPetClub_CRM_report.csv | platform | text | Contact channel (email, live chat, telephone) |
| PerfectPetClub_CRM_report.csv | type | text | Type of contact, e.g. complaint |
| PerfectPetClub_server_log.csv | datetime | text | Time of the web request |
| PerfectPetClub_server_log.csv | session_id | text | Website session identifier |
| PerfectPetClub_server_log.csv | ip | text | Visitor IP address |
| PerfectPetClub_server_log.csv | login | text | Login identifier |
| PerfectPetClub_server_log.csv | user_agent | text | Browser/device string |
| PerfectPetClub_survey.csv | email | text | Customer email (join key) |
| PerfectPetClub_survey.csv | reported_income | text | Income band reported by the customer |
| PerfectPetClub_survey.csv | nps_recommend | int | Likelihood to recommend |
| PerfectPetClub_survey.csv | satisfaction_score | int | Satisfaction rating |
| PerfectPetClub_survey.csv | online_comparison_freq | int | How often they compare prices online |

## SQLite tables (PerfectPetClub.db)

| Table | Columns |
| --- | --- |
| customer | id, name, email, password_hash, address_line_1, address_line_2, county, postcode, subscription_id |
| subscription | id, start_date, end_date, auto_renew, subscription_type_id |
| subscription_type | id, name, delivery_service |
| sale | id, order_date, expected_date, delivered_date, customer_id, payment_id |
| sale_product | id, quantity, sale_id, product_id |
| product | id, name, price, product_category_id |
| product_category | id, name |
| payment | id, amount, payment_gateway, transaction_reference |
| product_review | id, star_rating, product_id, customer_id, sale_id |
