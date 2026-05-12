# Краткий обзор проекта

**Автор:** Георгий Мамарин
**Тема:** детекция машинно-сгенерированных русских текстов
(CoAT / RuATD-2022, бинарная задача)

## Содержимое репозитория

| Артефакт | Файл |
|---|---|
| Отчёт (PDF, 7 страниц) | [`reports/report.pdf`](reports/report.pdf) |
| LaTeX-источник отчёта | [`reports/report.tex`](reports/report.tex) |
| README с воспроизводимостью | [`README.md`](README.md) |
| EDA | [`notebooks/01_eda.py`](notebooks/01_eda.py) |
| Код моделей и обучения | [`src/`](src/) |
| CLI-точки входа | [`scripts/`](scripts/) |
| Конфиги экспериментов | [`configs/`](configs/) |

## Главные результаты

| Метрика | Наш результат | Топ-1 МГУ-2022 |
|---|---|---|
| CoAT validation (24 628 примеров) | 0.8908 | — |
| RuATD-2022 public | **0.83211** | 0.830 |
| RuATD-2022 private | **0.82700** | 0.830 |

Превышение топ-1 МГУ-2022 на публичной части лидерборда подтверждено
несколькими вариантами решения; на приватной части разрыв $-0.003$
(подробности в отчёте, секция «Эксперименты»).

## Финальное решение на Kaggle

```
fileName:     meta_weighted_thr_-0.05.csv
description:  Meta-blend 0.3·(155k blend) + 0.7·(full blend), thr=-0.05
publicScore:  0.83140
privateScore: 0.82700
```

Лидерборд: <https://www.kaggle.com/competitions/ruatd-2022-bi/leaderboard>.
Все наши отправки классифицированы Kaggle как Late Submission
(соревнование закрылось в январе 2022) и видны только автору; цифры
независимо воспроизводимы подачей того же CSV с любого аккаунта.

## Воспроизводимость

См. [`README.md`](README.md) — раздел «Воспроизводимость» содержит полный
пайплайн: загрузка данных, обучение трёх энкодеров, вычисление признаков,
ансамблирование, отправка на лидерборд.

## Внешние ссылки

- HuggingFace dataset CoAT: <https://huggingface.co/datasets/RussianNLP/coat>
- RuATD-2022 shared task: arXiv:2206.01583
- CoAT (NLP 2024, Cambridge UP):
  <https://www.cambridge.org/core/journals/natural-language-processing/article/coat-corpus-of-artificial-texts/7E2CA97E21663CC031FB6BAFE56E0046>
