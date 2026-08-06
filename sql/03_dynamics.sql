-- Activity dynamics by client before cutoff.
SELECT client_id, count(DISTINCT store_id) AS n_stores
FROM purchases
WHERE transaction_datetime < cutoff
GROUP BY client_id;
