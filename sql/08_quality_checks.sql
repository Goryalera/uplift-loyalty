-- Future leakage check: every feature query must include transaction_datetime < cutoff.
SELECT count(*) AS future_rows
FROM purchases
WHERE transaction_datetime >= cutoff;
