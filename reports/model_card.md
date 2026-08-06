# Model Card

Данные: synthetic retail generator для CI/smoke и Kaggle Criteo Uplift для основного запуска.

## Метрики
| model | qini | auuc | uplift_at_10 | uplift_at_20 | auc |
| --- | --- | --- | --- | --- | --- |
| propensity | 0.0107 | 0.0348 | 0.2487 | 0.1781 | 0.6342 |
| s_learner | 0.0100 | 0.0341 | 0.1611 | 0.1577 | 0.6081 |
| t_learner | 0.0091 | 0.0331 | 0.1814 | 0.1120 | 0.5895 |
| x_learner | 0.0090 | 0.0331 | 0.1936 | 0.1955 | 0.5941 |
| transformed_outcome | 0.0053 | 0.0294 | 0.2115 | 0.2037 | 0.5471 |
| random | 0.0022 | 0.0263 | 0.0813 | 0.1442 | 0.4951 |

## Политики
| policy | coverage | profit |
| --- | --- | --- |
| send_none | 0.0000 | 0.0000 |
| send_all | 1.0000 | -43.2769 |
| random | 0.7504 | 108.4583 |
| propensity | 0.4504 | 430.9891 |
| uplift | 0.4504 | 430.9891 |

Ограничение: synthetic режим проверяет воспроизводимость и контракты, но не заменяет реальный causal вывод.