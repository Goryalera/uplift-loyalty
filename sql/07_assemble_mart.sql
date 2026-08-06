-- Assemble feature mart by joining SQL feature blocks with treatment and target labels.
SELECT *
FROM clients
JOIN uplift USING (client_id);
