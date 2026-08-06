-- RFM features must use only transactions with transaction_datetime < cutoff.
SELECT
  client_id,
  date_diff('day', max(transaction_datetime), cutoff) AS recency_days,
  count(DISTINCT transaction_id) AS frequency_30d,
  sum(purchase_sum) AS monetary_30d
FROM purchases
WHERE transaction_datetime < cutoff
GROUP BY client_id;
