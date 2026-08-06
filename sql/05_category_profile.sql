-- Category profile is dataset-dependent. Criteo has anonymized features, synthetic retail keeps product ids only.
SELECT client_id, count(DISTINCT product_id) AS distinct_products
FROM purchases
WHERE transaction_datetime < cutoff
GROUP BY client_id;
