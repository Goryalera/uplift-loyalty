# Uplift Loyalty Design

## Цель

Построить воспроизводимый Python 3.12 проект для uplift-моделирования маркетинговой коммуникации: кому отправлять промо, какую долю базы охватывать и сколько это дает в деньгах относительно политик "слать всем", random и propensity-targeting.

## Данные

Основной источник X5 из исходного ТЗ заменяется, потому что он недоступен в рабочем окружении как надежный источник. Основной датасет проекта: Kaggle `arashnic/uplift-modeling`, Criteo Uplift Modeling marketing campaign data. Он содержит randomized control trial, treatment indicator, binary conversion/visit labels, exposure и числовые признаки `f0`..`f11`.

Ограничение замены: Criteo не является loyalty/retail transactional dataset, поэтому полноценная SQL-инженерия покупательских чеков из X5 не воспроизводится один-в-один. Чтобы сохранить архитектурное требование ТЗ, проект будет иметь два режима:

- `criteo`: основной аналитический результат на реальном randomized marketing uplift датасете;
- `synthetic_retail`: маленький синтетический transactional dataset для проверки DuckDB SQL-витрины, временной границы `T0` и leakage-теста.

Hillstrom остается быстрым fallback/smoke dataset для end-to-end теста, если Kaggle credentials или сеть недоступны.

## Архитектура

CLI `experiments/run_pipeline.py` читает YAML-конфиги, загружает выбранный датасет, строит feature mart, валидирует эксперимент, обучает модели, оценивает uplift-метрики, переводит результаты в прибыль, сохраняет артефакты в `results/`, строит графики в `reports/figures/` и генерирует русскоязычные отчеты.

Код делится на стабильные модули:

- `config.py`: pydantic-конфиги и загрузка YAML;
- `data.py`: загрузка Criteo/Hillstrom/synthetic, локальное кеширование, нормализация колонок;
- `features.py` + `sql/`: DuckDB-витрина для synthetic_retail и passthrough/feature preparation для Criteo;
- `validation.py`: SRM, covariate balance, A/A;
- `models/`: единый протокол, S/T/X learner, transformed outcome, baselines, optional wrappers для causalml/econml;
- `evaluation.py`: Qini, AUUC, uplift@k, decile table, bootstrap;
- `economics.py`: factual bin uplift profit curve, optimal threshold, policy comparison, sensitivity;
- `experiment_design.py`: sample size, MDE, simulation check;
- `plots.py` и `report.py`: графики и markdown-отчеты.

## Модели

Обязательный минимальный набор:

- random targeting baseline;
- send-all/send-none policy metrics;
- propensity model baseline;
- S-learner;
- T-learner;
- X-learner;
- transformed outcome.

`causalml` uplift trees/forests и `econml` DR/CausalForest реализуются как optional models. Если зависимости не установлены или конфликтуют, registry помечает их unavailable, а основной pipeline продолжает работать.

Базовые estimators по умолчанию: `HistGradientBoostingClassifier` из scikit-learn для легкой установки и стабильных тестов. LightGBM/CatBoost можно подключить позже через config без изменения интерфейса моделей.

## Оценка

Качество считается только uplift-метриками и экономикой:

- Qini coefficient;
- AUUC;
- uplift@k;
- decile table с bootstrap confidence intervals;
- paired bootstrap для сравнения моделей;
- ROC-AUC считается только как иллюстрация того, что обычный AUC не выбирает uplift-модель.

Прибыль считается по фактическому uplift в бинах, а не по предсказанному uplift. Экономические допущения находятся в `configs/economics.yaml`.

## Проверки

Тесты покрывают:

- отсутствие future leakage через пересчет витрины на усеченных транзакциях;
- uplift-метрики на синтетике с известным эффектом;
- модели на синтетике с сильным эффектом;
- economic threshold и sensitivity;
- end-to-end smoke run с малым sample size.

CI-команды: `ruff check .`, `mypy src`, `pytest`.

## Артефакты

`data/` и `results/` не коммитятся. В репозитории остаются `.gitkeep`, конфиги, код, SQL, тесты, README и отчеты. `README.md` содержит конкретные числа последнего локального прогона, источник данных, ограничения замены X5 на Criteo, таблицу моделей и инструкцию воспроизведения.

## Источники

- Kaggle dataset: https://www.kaggle.com/datasets/arashnic/uplift-modeling
- TensorFlow Datasets Criteo description: https://www.tensorflow.org/datasets/catalog/criteo
