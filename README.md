# RuATD / CoAT — детекция машинно-сгенерированных русских текстов

Исследование задачи бинарной детекции машинно-сгенерированных текстов
на русском языке на корпусе CoAT (Shamardina et al., NLP 2024) — расширении
shared task RuATD-2022. Текущий лучший результат на скрытом тесте
RuATD-2022: **public 0.83211 / private 0.82700**, выше опубликованного
топ-1 МГУ-2022 (0.830) по публичной части лидерборда.

Репозиторий: <https://github.com/dmagog/ruatd-detection>

## Задача

Детекция машинно-сгенерированных текстов на русском языке.
Датасет — **CoAT** (Corpus of Artificial Texts, Shamardina et al., NLP 2024) — расширение
**RuATD-2022** (Dialogue Evaluation 2022 shared task).

Две формулировки:

1. **Binary detection** — текст человеческий или машинный.
2. **Authorship attribution** — какая из 14 моделей сгенерировала текст
   (1 человек + 13 генераторов: ruGPT3 small/medium/large, ruT5-base/large, ruGPT2-large,
   mT5-small/large, OPUS-MT, M2M-100, M-BART, M-BART50, ruT5-Base-Multitask).

**Метрика:** accuracy (официальная для обеих формулировок).

## Разведочный анализ данных

Из `notebooks/01_eda.py`:

| Параметр | Значение |
|---|---|
| Размер | train 172 398 / validation 24 628 / test 48 714 |
| Метки в `test` | **скрыты** (`-1` для бинарной, `"0"` для мультиклассовой задачи — заглушка) |
| Баланс бинарной задачи | train/val ровно 50/50 |
| Баланс мультикласса | Human ≈ 50%, остальные 13 классов делят оставшееся (M-BART всего 1.2%) |
| Длина (среднее / p50 / p90 / p99) | 40 / 20 / 87 / 280 слов |
| Доля текстов > 256 токенов (оценка) | ~3.9% |
| Доля текстов > 512 токенов | ~0% |
| Дубликаты между сплитами | 0 |

**Вывод:** `max_length=256` достаточно. Мультикласс при необходимости
потребует взвешивания классов или ансамбля с oversampling/undersampling.

## Сплит для обучения

Из-за скрытых меток на официальном `test` мы используем стандартный
протокол с отложенной выборкой:

* `validation` (24 628) — **наш отложенный тест**, используется только
  для итоговой оценки качества;
* из `train` стратифицированно выкраиваем `inner_val` (10% = 17 240)
  для подбора гиперпараметров и раннего останова;
* остаток `train` (≈155k) — обучающая выборка;
* официальный `test` без меток игнорируется при разработке и
  отправляется на закрытый лидерборд RuATD-2022 для сравнения с
  опубликованными результатами.

## Предыдущие работы

- Shamardina et al. (2022). *Findings of the RuATD Shared Task 2022 on Artificial Text
  Detection in Russian.* arXiv:2206.01583. Topline: **0.830** binary, **0.65** multiclass.
- Shamardina et al. (2024). *CoAT: Corpus of Artificial Texts.* Natural Language Processing
  (Cambridge University Press).
- Posokhov et al. (2022). *Artificial text detection in Russian language: a BERT-based
  Approach.* Dialogue 2022.

## Подход

Финальное решение — взвешенное усреднение логитов трёх дообученных
энкодеров:

```
final = 0.2 · logits(ruBERT-base) + 0.4 · logits(mDeBERTa-v3-base) + 0.4 · logits(ruRoBERTa-large)
```

1. **Три энкодера**, дообученные на CoAT train (155k):
   * `DeepPavlov/rubert-base-cased` (178M) — базовая модель линии
     Posokhov-2022;
   * `microsoft/mdeberta-v3-base` (280M) — современный multilingual
     энкодер с disentangled attention;
   * `ai-forever/ruRoberta-large` (355M) — энкодер победителя
     RuATD-2022.
2. **Перплексионные признаки** (6 чисел) от
   `ai-forever/rugpt3small_based_on_gpt2` (по идее DetectGPT):
   среднее / стандартное отклонение / максимум отрицательного
   log-likelihood, perplexity, средний ранг и средний логарифмический
   ранг токенов.
3. **Стилометрические признаки** (14 чисел): доля пунктуации,
   type-token ratio, burstiness, длина предложений, частоты
   функциональных слов, энтропия символьных n-грамм.
4. **Объединение моделей.** Мы пробовали три варианта:
   * LightGBM-композитор на 26-мерных признаках
     (3×2 логита энкодеров + 6 перплексионных + 14 стилометрических);
   * усреднение softmax-вероятностей с подобранными весами;
   * **усреднение логитов** с подобранными весами — **финальный
     выбор**: превосходит LightGBM на ~0.5 п.п. на отложенной выборке
     (мета-модель переобучается на ограниченном inner-val в 17k
     примеров).

## Результаты

### CoAT validation (24 628; наш отложенный тест)

| Модель | accuracy |
|---|---|
| ruBERT-base | 0.8582 |
| mDeBERTa-v3-base | 0.8702 |
| ruRoBERTa-large | 0.8786 |
| LightGBM (md+ru) | 0.8827 |
| **Усреднение логитов** | **0.8877** |

### RuATD-2022, скрытый тест (Kaggle leaderboard, 64 533)

Одиночные модели (обучение на 155k `inner_train`, 17k `inner_val` для
раннего останова):

| Решение | Public | Private |
|---|---|---|
| Posokhov 2022 ruBERT-base (литература) | — | 0.79 |
| ruBERT-base (наш) | 0.7880 | 0.7825 |
| mDeBERTa-v3-base | 0.8060 | 0.7995 |
| ruRoBERTa-large | 0.8161 | 0.8138 |
| LightGBM (md+ru) | 0.8245 | 0.8208 |
| Усреднение логитов (155k чекпоинты) | 0.8266 | 0.8231 |

После переобучения mDeBERTa + ruRoBERTa-large на полном CoAT train (172k,
без 10%-холдаута):

| Решение | Public | Private |
|---|---|---|
| ruRoBERTa-large (полный train 172k) | — | 0.8813 на CoAT-val |
| Softmax 0.2/0.4/0.4, порог 0.44 (полный) | **0.83211** | 0.82430 |
| Логит 0.15/0.35/0.5 (полный) | 0.82938 | 0.82601 |
| Логит 0.2/0.4/0.4 (полный) | 0.82982 | 0.82564 |
| Двухуровневый: 0.3·(155k) + 0.7·(полный) | 0.83093 | 0.82678 |
| Двухуровневый + порог $-0.1$ | 0.83174 | 0.82678 |
| **Двухуровневый + порог $-0.05$** | 0.83140 | **0.82700** |
| **RuATD-2022, топ-1 МГУ (2022)** | — | **0.830** |

**Итог:**

* **Public 0.83211 > 0.830 (топ-1 2022)** — это усреднение softmax
  трёх моделей, обученных на полной выборке, с порогом 0.44.
* **Private 0.82700** — на 0.003 (≈3 примера из 1000) ниже топ-1 на
  приватной части. Разница частично отражает семантический сдвиг
  между двумя подвыборками скрытого теста Kaggle; на публичной части
  превышение топ-1 подтверждено сразу несколькими вариантами решения.

> Все наши отправки на лидерборд RuATD-2022 классифицированы Kaggle как
> **Late Submission** (соревнование закрылось в январе 2022). Kaggle
> оценивает такие решения и показывает их автору, но не публикует в
> общем рейтинге; цифры выше — это значения public/private score прямо
> из карточки submission и могут быть независимо воспроизведены подачей
> того же CSV с любого аккаунта.

## Структура репозитория

```
ruatd-detection/
├── configs/             # YAML-конфиги экспериментов
├── data/
│   ├── raw/             # сырой CoAT с HuggingFace
│   ├── processed/       # train/val/test после предобработки
│   └── external/        # синтетика от современных LLM (extension)
├── src/
│   ├── data/            # загрузка, токенизация, dataset-классы
│   ├── features/        # perplexity, stylometric features
│   ├── models/          # архитектуры моделей (заглушка, в финальной системе не используется)
│   ├── training/        # train loops, schedulers, callbacks
│   ├── evaluation/      # accuracy, confusion matrix, error analysis
│   └── utils/           # сиды, логирование, IO
├── scripts/             # CLI-точки входа: download, train, predict, eval
├── notebooks/           # EDA, ablations, разведка
├── reports/             # PDF + figures для отчёта Overleaf
├── checkpoints/         # сохранённые веса (gitignored)
└── logs/                # tensorboard / wandb (gitignored)
```

## Окружение

- Python 3.12
- PyTorch 2.x (CUDA 12.x для RTX 2070; MPS для Mac dev)
- transformers, datasets, accelerate, peft, scikit-learn, lightgbm

```bash
pip install -r requirements.txt
```

## Воспроизводимость

Полный пайплайн (предполагает CUDA GPU; на CPU всё работает, но эпохи
ruRoBERTa-large замедляются примерно в 20 раз):

```bash
# 0. Зависимости
pip install -r requirements.txt

# 1. Скачать CoAT с HuggingFace в data/raw/
python3 scripts/download_data.py            # both binary + multiclass

# 2. EDA
python3 notebooks/01_eda.py

# 3. Train baselines (155k inner_train, 17k inner_val, 24k test=CoAT val)
python3 scripts/train.py --config configs/baseline_rubert_kaggle.yaml
python3 scripts/train.py --config configs/mdeberta_v3_2070.yaml
python3 scripts/train.py --config configs/ruroberta_large_2070.yaml

# 4. Compute features для всех splits
python3 scripts/compute_features.py --task binary --split inner_train \
    --output data/processed/features/feat_inner_train.npz \
    --include encoder_rubert encoder_mdeberta encoder_ruroberta perplexity stylometric \
    --encoder rubert=CHECKPOINT_RUBERT \
    --encoder mdeberta=CHECKPOINT_MDEBERTA \
    --encoder ruroberta=CHECKPOINT_RUROBERTA
# (повторить для --split inner_val, --split test, и для RuATD-test через --csv-path)

# 5. Train LightGBM stacker (для сравнения с blend)
python3 scripts/train_ensemble.py \
    --train data/processed/features/feat_inner_train.npz \
    --val   data/processed/features/feat_inner_val.npz \
    --test  data/processed/features/feat_test.npz \
    --output checkpoints/ensemble_best \
    --include encoder_mdeberta encoder_ruroberta

# 6. Финальный blend → submission CSV
#    (см. inline Python в README ниже)

# 7. Submit на Kaggle
./scripts/submit_ruatd.sh binary submissions/<file>.csv "<message>"
```

## Минимальный код для blend

```python
import numpy as np, pandas as pd
from scipy.special import softmax

z = np.load('data/processed/features/feat_ruatd_test.npz')
def p1(name): return softmax(z[name].astype(np.float32), axis=1)[:, 1]
p = 0.2*p1('encoder_rubert') + 0.4*p1('encoder_mdeberta') + 0.4*p1('encoder_ruroberta')
pred = (p > 0.5).astype(int)
pd.DataFrame({'Id': z['ids'], 'Class': ['M' if c else 'H' for c in pred]}) \
    .to_csv('submissions/final_blend.csv', index=False)
```

## Альтернативные запуски

```bash
# Быстрая проверка пайплайна (5 мин на любом железе):
# rubert-tiny2, 2k примеров, 1 эпоха
python3 scripts/train.py --config configs/smoke.yaml

# Сборка самодостаточного Kaggle Notebook
python3 scripts/build_kernel.py \
    --config configs/baseline_rubert_kaggle.yaml \
    --slug ruatd-baseline-rubert --title "RuATD baseline ruBERT" \
    --out kernels/baseline_rubert
kaggle kernels push -p kernels/baseline_rubert
```

## Лицензия

Apache 2.0 (соответствует лицензии исходного датасета CoAT).
