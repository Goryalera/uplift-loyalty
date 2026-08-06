-- DuckDB schema placeholder for normalized retail source tables.
CREATE TABLE IF NOT EXISTS clients AS SELECT * FROM clients_source;
CREATE TABLE IF NOT EXISTS purchases AS SELECT * FROM purchases_source;
CREATE TABLE IF NOT EXISTS uplift AS SELECT * FROM uplift_source;
