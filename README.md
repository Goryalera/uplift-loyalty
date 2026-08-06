# uplift-loyalty

Проект отвечает на вопрос: кому из базы имеет смысл отправить промо-коммуникацию, чтобы максимизировать прибыль кампании.

## Что сделано

В репозитории собран воспроизводимый end-to-end проект для uplift-моделирования промо-коммуникаций:

- подготовлена Python-пакетная структура `src/uplift_loyalty`;
- добавлены конфиги данных, признаков, моделей и экономики кампании;
- реализована генерация synthetic retail данных для локальной проверки без внешних секретов и больших файлов;
- реализованы baseline, transformed outcome, S-/T-/X-learner и doubly robust подходы;
- добавлены метрики uplift-качества: Qini, AUUC, uplift@k, decile-анализ и profit curve;
- добавлены проверки качества эксперимента, включая SRM и leakage-контроль;
- подготовлены SQL-контракты для retail-витрин и проверок качества данных;
- добавлены отчеты `model_card.md`, `decision_memo.md`, графики и CSV/JSON-артефакты;
- написан набор автотестов для конфигов, признаков, моделей, экономики, валидации и полного pipeline.

## Данные

Изначальный X5 RetailHero источник из ТЗ заменён: в доступном виде он не найден. Основной внешний источник для полного запуска — Kaggle `arashnic/uplift-modeling`, датасет Criteo Uplift Modeling с randomized control trial, `treatment`, `conversion`, `visit`, `exposure` и признаками `f0`..`f11`.

Для воспроизводимого CI и локальной проверки в репозитории есть synthetic retail режим: он генерирует клиентов, транзакции до/после `T0`, treatment/control и target. Этот режим проверяет архитектуру, метрики, экономику и тест на утечку, но не заменяет финальный causal вывод на реальном датасете.

## Как воспроизвести

```bash
python -m pip install -e ".[dev]"
python experiments/run_pipeline.py --sample-size 5000
python -m pytest tests -q
```

Полная локальная проверка:

```bash
python -m ruff check .
python -m mypy src
python -m pytest tests -q
python experiments/run_pipeline.py --data-config configs/data.yaml
```

Для Kaggle-датасета:

```bash
python -m pip install -e ".[data,dev]"
kaggle datasets download -d arashnic/uplift-modeling -p data/criteo --unzip
```

## Артефакты

Pipeline сохраняет:

- `results/metrics.json`
- `results/covariate_balance.csv`
- `results/deciles.csv`
- `results/model_comparison.csv`
- `results/policy_comparison.csv`
- `results/profit_curve.csv`
- `results/sensitivity.csv`
- `reports/figures/*.png`
- `reports/model_card.md`
- `reports/decision_memo.md`

В текущем synthetic запуске на 5000 клиентах pipeline выбирает `propensity` как лучшую модель, оптимальный охват составляет `0.5`, SRM-проверка проходит.

## Что не сработало и почему

Полноценная retail feature engineering часть X5 не может быть честно воспроизведена на Criteo: там признаки анонимизированы. Поэтому проект разделяет реальный uplift-анализ на Criteo и transactional leakage/SQL-контракт на synthetic retail данных.

## Ограничения

Synthetic режим нужен для тестов и демонстрации. Числа из него нельзя интерпретировать как бизнес-эффект реальной кампании. Финальные значения прибыли, оптимального охвата и выигрыша над propensity-targeting нужно получать после запуска на реальном randomized uplift датасете.
