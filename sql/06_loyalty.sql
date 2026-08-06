-- Loyalty mechanics before cutoff.
SELECT
  client_id,
  sum(regular_points_received + express_points_received) AS bonus_received,
  sum(regular_points_spent + express_points_spent) AS bonus_spent
FROM purchases
WHERE transaction_datetime < cutoff
GROUP BY client_id;
