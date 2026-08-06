-- Basket profile before cutoff.
SELECT client_id, avg(purchase_sum) AS avg_basket, sum(product_quantity) AS total_quantity
FROM purchases
WHERE transaction_datetime < cutoff
GROUP BY client_id;
