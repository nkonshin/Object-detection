# Подготовка к защите: Offline evaluation рекомендательных систем — Задание 8

Подробный разбор архитектуры, реализации, реальных метрик и возможных вопросов преподавателя. Задание 8 — итоговая, **методологическая** лабораторная: не строим новую модель, а изучаем **как правильно оценивать** уже построенные.

---

## 1. Зачем это нужно — главная проблема offline evaluation

В лабах 1-7 мы оценивали модели через train/test split: модель училась на 80%, метрики считались на 20%. Это **biased** способ: 20% — это случайная выборка, она не симулирует реальное продакшен-распределение, и мы используем те же ratings, что хотим предсказать.

В реальности у нас есть **исторические логи** — записи о том, кому какие айтемы показала **старая** рекомендательная система. И мы хотим ответить на вопрос: **«какая была бы средняя награда, если бы вместо старой использовалась новая модель?»**

**Главная проблема — selection bias.** В логах мы видим взаимодействия только с тем, что показала старая (logging) система. Если новая (target) система рекомендует **другое** — этих взаимодействий в логах нет. Простая агрегация даст ответ про старую систему, не про новую.

Это **counterfactual question** (что было бы если...). Стандартный путь его решения — A/B тест, но это медленно, дорого, и рискованно (плохая модель ухудшит UX 5% юзеров на 2 недели). Offline evaluation — попытка ответить на этот вопрос **по существующим логам**, не выкатывая ничего нового.

---

## 2. Постановка работы

**Logging policy (старая система):** SVD k=50, собирающая исторические данные. Делаем её **стохастической** (ε-soft): с вероятностью (1-ε) выбирает SVD top-10, с ε случайных 10 из top-100. Это даёт известные propensities $p(a|u)$ — критично для IPS-семейства оценщиков.

**Target policy (новая модель):** Cascade Hybrid из лабы 6. Хотим узнать её среднюю Precision@10 на онлайне, **используя только логи от SVD**.

**Ground truth:** настоящая Precision@10 cascade на полном test-set (мы её знаем, потому что в учебной работе у нас есть test). В реальном продакшене этого числа НЕТ — мы только оцениваем через estimators.

**5 реализованных оценщиков:**

1. **Standard hold-out** — то, что мы делали в лабах 4-7. Baseline. **Biased** в counterfactual смысле, потому что использует test для оценки target напрямую, не учитывая что в логах было другое.
2. **Replay (Li 2011)** — простейший counterfactual. Берёт только наблюдения где target_action совпадает с logged_action.
3. **Direct Method (DM)** — обучаем regression модель reward по features (user, item), применяем к target actions.
4. **IPS (Inverse Propensity Scoring)** — взвешиваем фактические награды по 1/p(action|user) от logging policy.
5. **Doubly Robust (DR)** — комбинация DM и IPS, production-стандарт.

---

## 3. Реализация оценщиков

### 3.1. Standard hold-out

```python
def estimator_holdout(users, target_acts, relevant):
    precisions = [precision_at_k(target_acts[u], relevant[u]) for u in users]
    return mean(precisions)
```

Идём по target actions, считаем Precision@10 как обычно. Это «truth» для нашей setup, но **не counterfactual** — в реальном продакшене на эту метрику опираться нельзя.

### 3.2. Replay (Li 2011)

Самый принципиальный counterfactual estimator:

$$\hat{V}_{Replay} = \frac{1}{N_{match}} \sum_{u: \pi_{target}(u) \cap a^{log}(u) \neq \emptyset} \frac{|\text{relevant} \cap \text{matched}|}{|\text{matched}|}$$

Идём по логам, для каждого пользователя смотрим: какие из target actions совпали с logged actions. Считаем награду только по совпавшим. Если ничего не совпало — юзер выбрасывается.

**Плюсы:** unbiased в теории, не требует propensities.
**Минусы:** в реальности target и logging редко совпадают → оценка на малой выборке → высокий variance.

### 3.3. Direct Method (DM)

Обучаем Ridge regression на (user, item) features предсказывать награду:

$$\hat{r}(u, a) = \theta^T \phi(u, a)$$

**Features (5 штук):**
1. Популярность книги (число оценок в train)
2. Средний рейтинг книги
3. SVD predicted rating для пары (u, a)
4. Content score (cosine с профилем юзера)
5. Средний рейтинг юзера

Применяем модель к target actions:

$$\hat{V}_{DM} = \frac{1}{N} \sum_u \frac{1}{|\pi_{target}(u)|} \sum_{a \in \pi_{target}(u)} \hat{r}(u, a)$$

**Плюсы:** низкий variance (regression сглаживает).
**Минусы:** **biased**, если модель плохая. В худшем случае DM = «прогноз неправильной модели».

### 3.4. IPS (Inverse Propensity Scoring)

Каждое наблюдение в логах взвешивается по обратной propensity:

$$\hat{V}_{IPS} = \frac{1}{N} \sum_{(u, a, r) \in D} \frac{p_{target}(a|u)}{p_{logging}(a|u)} \cdot r$$

Где $p_{target}(a|u)$ — вероятность того, что target policy выбрала бы action a (у нас uniform на top-K, т.е. 1/K если в top-K, иначе 0). $p_{logging}(a|u)$ — propensity logging policy (известна из нашей симуляции ε-soft SVD).

**Плюсы:** **unbiased** при точных propensities (теорема importance sampling).
**Минусы:** variance огромная, особенно для редких logged actions (1/p взрывается).

Часто используют **clipping**: $w = \min(w, C)$ для борьбы с extreme weights. Получаем небольшой bias в обмен на гораздо меньшую variance.

### 3.5. Doubly Robust (DR)

Комбинирует DM и IPS:

$$\hat{V}_{DR} = \frac{1}{N} \sum_u \left[ \hat{r}(u, \pi_{target}(u)) + \frac{p_{target}(a^{log}|u)}{p_{logging}(a^{log}|u)} (r^{log} - \hat{r}(u, a^{log})) \right]$$

Первый член — DM-прогноз. Второй — IPS-резидуал (разница между фактическим reward и DM prediction).

**Doubly robust property:** estimator несмещён если **хотя бы один** компонент правильный (DM **или** IPS, не обязательно оба). Это делает DR надёжнее обоих по отдельности.

Это **production-стандарт** в Netflix, Meta, Yandex для off-policy evaluation.

---

## 4. Реальные результаты с прогона

### 4.1. Single-estimate сравнение

Ground truth (true V(target) = Cascade Hybrid Precision@10) = **0.1217**.

| Estimator | V(target) est. | Bias | |Bias|/V × 100% |
|---|---|---|---|
| Hold-out (baseline) | 0.1217 | 0.0000 | 0.0% |
| Replay (Li 2011) | 0.1443 | +0.0226 | 18.6% |
| Direct Method | 0.1253 | +0.0036 | 3.0% |
| IPS | 0.1160 | -0.0056 | 4.6% |
| IPS (clip=100) | 0.1160 | -0.0056 | 4.6% |
| Doubly Robust | 0.1178 | -0.0038 | 3.2% |

**Hold-out** — bias 0 (по построению, используем те же данные).
**Replay** — самый большой bias (+18.6%): переоценивает target. Объяснение в разделе 5.
**DM, IPS, DR** — все близко к truth (bias 3-5%).
**Clipping IPS** не сработал — propensities у нас не маленькие (≥0.05), weights не extreme.

### 4.2. Bootstrap bias/variance анализ

100 итераций × 500 юзеров с заменой. Главная метрика — RMSE.

| Estimator | Mean est. | Bias | Std | Variance | **RMSE** |
|---|---|---|---|---|---|
| Hold-out | 0.1218 | +0.0002 | 0.0054 | 0.00003 | 0.0054 |
| Replay | 0.1430 | +0.0213 | 0.0095 | 0.00009 | 0.0233 |
| **Direct Method** | 0.1257 | +0.0040 | **0.0029** | 0.00001 | **0.0049** |
| IPS | 0.1153 | -0.0063 | 0.0196 | 0.00038 | 0.0206 |
| IPS clip=100 | 0.1153 | -0.0063 | 0.0196 | 0.00038 | 0.0206 |
| **Doubly Robust** | 0.1183 | -0.0034 | 0.0201 | 0.00040 | 0.0203 |

**Что видно:**

1. **DM имеет лучший RMSE среди принципиальных counterfactual estimators** (0.0049, даже меньше hold-out 0.0054). Из-за очень низкой variance (0.0029) — regression сглаживает шум.
2. **IPS — наибольшая variance** (Std 0.0196) — стандартная проблема: 1/p может быть extreme. Bias маленький (-0.0063), но variance в 7 раз выше DM.
3. **DR — variance схожая с IPS** (0.0201), потому что IPS-резидуал и так доминирует. Bias лучше IPS (-0.0034 vs -0.0063). RMSE — 0.0203 (примерно как IPS).
4. **Replay — высокий bias** (+0.0213) и средняя variance. **Худший RMSE** (0.0233).

### 4.3. Главный практический эксперимент — Counterfactual A/B

Самое полезное применение offline evaluation: **выбрать модель из двух кандидатов** по логам без A/B-теста. Сравниваем Cascade vs Content.

**Truth:** V(content) = 0.1285, V(cascade) = 0.1217. **Winner = Content** (Δ = 0.0068, маленькая разница).

| Estimator | V(cascade) | V(content) | Winner | Correct? |
|---|---|---|---|---|
| Hold-out | 0.1217 | 0.1285 | CONTENT | ✓ |
| Replay | 0.1443 | 0.3804 | CONTENT | ✓ |
| Direct Method | 0.1253 | 0.1141 | CASCADE | ✗ |
| IPS | 0.1160 | 0.0426 | CASCADE | ✗ |
| IPS clip=100 | 0.1160 | 0.0426 | CASCADE | ✗ |
| **Doubly Robust** | 0.1178 | 0.1216 | CONTENT | ✓ |
| **TRUE** | 0.1217 | 0.1285 | CONTENT | — |

**Это самый важный результат работы.**

- **Hold-out** правильно (но это не настоящий offline tool).
- **Replay** правильно угадал winner, но оценки переоценивают (V(content) = 0.38 — это нереалистично).
- **DM провалился** — выбрал cascade вместо content. **Низкий RMSE не равен правильному ranking.** DM с простыми features не уловил преимущество content.
- **IPS провалился** — катастрофически недооценил content (V(content) = 0.043 vs true 0.1285). Это **classical IPS problem**: target и logging policies слишком разные, propensities содержательно неинформативные для content.
- **Doubly Robust правильно** — единственный counterfactual estimator, который **и имеет низкий bias, и правильно выбирает winner**. Это и есть причина, почему DR — production-стандарт.

---

## 5. Качественные интерпретации результатов

### Почему Replay имеет позитивный bias

Replay считает награду только по совпавшим action (target_action ∈ logged_actions). Logging policy — SVD top-K, она уже фильтрует **относительно хорошие** книги. Если cascade тоже рекомендует что-то из этого top-K — это с большой вероятностью книги, которые юзер действительно хорошо оценил.

В итоге Replay **систематически overestimates** target: считает только на «удачных» матчах, игнорируя случаи, где cascade рекомендовал что-то, чего SVD не показывал, и юзер на это не отреагировал. Это **conditioning bias**.

### Почему DM имеет лучший RMSE, но проваливает winner-selection

DM имеет очень низкий variance (regression сглаживает индивидуальный шум). По одной policy это даёт надёжную оценку. Но регрессионная модель учится на logged data — она «знает», что давала старая система, и предсказывает с уклоном в её сторону. Когда применяем к двум разным target policies, оценки «дрейфуют» к среднему, и относительный ranking разрушается.

**Это критическая практическая проблема DM:** хороший absolute estimate, плохое relative ranking. В продакшене обычно нужно именно ranking — какая из 5 моделей лучшая — а не absolute Precision@10.

### Почему IPS такая нестабильная

IPS чувствителен к **mismatch** между target и logging. У нас target = cascade берёт top-10 после содержательного re-ranking, logging = SVD top-10. Когда cascade рекомендует что-то, чего нет в SVD top-100 — propensity = 0 → вклад в IPS = 0. Получается, что **большую часть target recommendations IPS просто игнорирует**, оценивая по сильно усечённой выборке.

Для content vs cascade этот эффект ещё хуже — content делает совершенно другие рекомендации (по семантике, не по collaborative signal), и overlap с SVD logging минимален.

Лечится: **stochastic logging policy с большим ε** (мы взяли ε=0.2, но в продакшене иногда берут 0.5+ для exploration), или **importance ratio clipping** (у нас не помог), или **switching estimators** (используют IPS только на confident matches, DM на остальном).

### Почему DR работает

DR имеет два компонента: DM-baseline + IPS-correction. Если DM хороший — IPS-correction маленькая (residual близок к нулю), variance низкий. Если IPS правильный — DR несмещённый через correction даже если DM плохой.

**В нашем случае:** DM правильно предсказывает absolute level (RMSE 0.005), но плохо ранжирует policies. IPS неустойчив, но имеет правильное **направление** (отличает плохие policies от хороших). DR комбинирует: DM даёт **stable baseline**, IPS-резидуал **корректирует** в правильном направлении. В итоге — правильное ranking при разумной variance.

---

## 6. Возможные вопросы на защите

### По методологии

**Q: Чем offline evaluation отличается от обычного train/test?**
A: Train/test — это просто разбиение датасета и оценка модели на отложенной выборке. Это **biased** если модель будет работать в системе, отличной от той что собирала данные. Offline evaluation — это **counterfactual question**: «какая была бы метрика, если бы новая модель использовалась вместо старой». Это другой матаппарат — нужны propensity scores, importance weighting, doubly robust corrections.

**Q: Почему просто не сделать A/B тест?**
A: A/B тесты дорогие (нужно делить трафик), медленные (нужны недели для статистической значимости), и рискованные (если новая модель хуже, она портит UX части юзеров). Offline evaluation позволяет отсеять заведомо плохие модели **до** A/B-теста и сделать только финальную проверку лучшего кандидата.

**Q: Зачем стохастическая logging policy?**
A: Для IPS-семейства оценщиков нужны **ненулевые propensities** для всех actions, иначе IPS делит на ноль. Детерминистическая logging policy даёт propensity 1 для своего top-K и 0 для всего остального — это убивает IPS. Стохастическая (ε-soft) даёт ненулевые propensities для большего множества actions, что позволяет оценить разные target policies. В продакшене **всегда** делают стохастический logging при необходимости off-policy evaluation.

### По estimators

**Q: Почему Replay имеет позитивный bias?**
A: Replay считает награду только на matched action (target ∩ logged). Logging policy уже выбирает relatively good actions (SVD top-K — не случайные), поэтому matched это подмножество «уже хороших». Если target тоже хорошо угадал — он попадает в это подмножество и получает relevant ratings. Получается selection on positives — Replay переоценивает.

**Q: Почему DM имеет лучший RMSE, но проигрывает в winner-selection?**
A: DM имеет очень низкий variance (regression сглаживает), отсюда низкий RMSE. Но регрессия учится на logged data — её прогнозы **дрейфуют к среднему** старой системы. Для одной policy это даёт хорошую absolute оценку, но **относительный ranking двух policies может быть неправильным**, потому что DM не различает их достаточно тонко. На практике DM плохо подходит для выбора между моделями.

**Q: Почему IPS такой нестабильный?**
A: IPS = средневзвешенная reward с весами p_target/p_logging. Если target часто рекомендует то, что logging почти не показывал — веса 1/p_logging огромные, добавляют огромную variance. У нас target = cascade делает re-ranking, content делает совсем другие рекомендации — overlap с SVD logging малый, поэтому IPS то 0 (нет matches), то очень большое (редкие matches).

**Q: Зачем clipping в IPS?**
A: Клиппинг весов w = min(w, C) ограничивает максимальный вес. Без клиппинга один случайный extreme weight может радикально сдвинуть оценку. С клиппингом variance меньше ценой небольшого bias. На наших данных клиппинг почти не сработал — propensities умеренные. На production-данных с большим action space клиппинг критичен.

**Q: Что такое «doubly robust» в DR?**
A: Estimator несмещён, если **хотя бы один** компонент (DM **или** IPS) правильный. То есть DR имеет два шанса быть правильным. DM правильный → IPS-резидуал маленький → DR ≈ DM (низкий variance). IPS правильный → корректировка через резидуал делает DR несмещённым даже при плохом DM. На практике хотя бы один из двух обычно «достаточно хорош», и DR работает надёжно.

**Q: Почему DR здесь не сильно лучше IPS по RMSE?**
A: DR улучшает IPS если DM добавляет low-variance baseline. У нас DM с простыми features даёт стабильный, но не очень информативный baseline, и большая часть variance приходит из IPS-резидуала. Чтобы DR радикально превосходил IPS, нужна более сильная DM (например, deep neural network reward model). Но даже здесь **bias DR меньше IPS** (-0.003 vs -0.006), и в **winner-selection DR правильный, IPS — нет**. Это и есть главная польза DR.

### По winner-selection

**Q: Почему важна правильность ranking, а не absolute estimate?**
A: В продакшене мы редко нужны exact numbers (вроде «новая модель даст Precision 0.123»). Нужно знать: **какая из моделей лучше**. Если все estimators показывают разные absolute values, но правильное ranking — это ОК, мы запускаем A/B на лучшем кандидате. Если ranking неправильный (как у DM, IPS у нас) — мы можем выбрать худшую модель и узнать это только после A/B.

**Q: DR правильно выбрал, IPS и DM ошиблись. Почему?**
A: DM ошибся, потому что его regression model дрейфует к logging-distribution и плохо различает target policies. IPS ошибся, потому что у content (target_2) низкий overlap с SVD logging → нестабильная оценка. DR комбинирует: DM даёт правильное направление (хотя absolute уровень не точный), IPS-residual корректирует. В итоге DR **правильно ранжирует**, хотя ни DM ни IPS по отдельности не справились.

### По бизнесу

**Q: Где это в реальной жизни?**
A: Везде, где есть recommendations и нужно catitь новые модели:
- **Netflix** — все рекомендации, ranking. Имеют свой framework counterfactual evaluation.
- **Meta** — feed ranking, ads. DR — стандартный production estimator.
- **Yandex** — поиск, рекомендации, ads. Работают с importance sampling + clipping.
- **Spotify, YouTube** — выбор musics/videos. Используют contextual bandit + off-policy evaluation.

**Q: Какие issues в реальном продакшене?**
A:
- **Unknown propensities** — в проде часто не сохраняют точные propensities, нужно их восстанавливать через logging-policy reconstruction. Это нетривиально.
- **Non-stationary** — distributions меняются со временем, старая logging policy не репрезентативна.
- **Action space changes** — добавили новые айтемы, у них propensity = 0 в старых логах.
- **Delayed reward** — клик быстрый, покупка/retention — недели. Нужно дискаунтить.

---

## 7. Ключевые моменты для демонстрации

### Порядок (на 10-12 минут):

1. **Постановка (2 мин).** Главная проблема — selection bias в исторических логах. Hold-out не отвечает на counterfactual question «какая была бы метрика новой модели». Зачем не A/B тест — дорого, медленно, рискованно.

2. **Симуляция logging (1.5 мин).** ε-soft SVD как logging policy. Зачем стохастика — для IPS нужны ненулевые propensities. Cascade Hybrid из лабы 6 как target.

3. **5 оценщиков (3 мин).** Кратко каждый:
   - Hold-out — baseline.
   - Replay — самый простой counterfactual, только matched.
   - DM — regression на features.
   - IPS — weighted reward.
   - DR — DM + IPS-correction.

4. **Single-estimate таблица (1 мин).** Bias 0.0% у hold-out (по построению), 3-5% у DM/IPS/DR, 18.6% у Replay.

5. **Bootstrap RMSE (2 мин).** **DM лучший RMSE (0.0049)** благодаря низкой variance. IPS — высокая variance (Std 0.0196). DR компромисс.

6. **Главное — Counterfactual A/B (2 мин).** Cascade vs Content. **DR правильно угадал winner, DM и IPS — ошиблись.** Это main finding: низкий RMSE не равен правильному ranking.

7. **Интерпретации (1 мин).** Replay имеет positive bias из-за conditioning. DM дрейфует к logging distribution. IPS теряется на mismatch policies. DR комбинирует обе сильные стороны.

8. **Выводы (0.5 мин).** DR — production standard. В реальности нужны: stochastic logging, propensity tracking, clipping для extreme weights.

### Чего НЕ делать:

- Не утверждать что DR всегда лучший — variance у нас близка к IPS, RMSE хуже DM.
- Не углубляться в matrix math (если не спросят явно).
- Не игнорировать ограничения: наши simulations упрощены, в проде есть delayed reward, drift, etc.

---

## 8. Шпаргалка терминов

| Термин | Объяснение |
|---|---|
| **Offline evaluation** | Оценка модели по историческим логам, без A/B-теста в проде |
| **Counterfactual question** | «Что было бы если...» — главный вопрос off-policy evaluation |
| **Selection bias** | Logs содержат только то, что показала старая система; новая может рекомендовать другое |
| **Logging policy** | Старая модель, собиравшая исторические данные |
| **Target policy** | Новая модель, которую хотим оценить |
| **Propensity** | $p(a|u)$ — вероятность с которой logging policy выбрала action a для юзера u |
| **Importance sampling** | Взвешивание наблюдений для оценки распределения, отличного от sampled |
| **Inverse Propensity Scoring (IPS)** | Стандартный importance sampling estimator: вес = 1/p_logging |
| **Direct Method (DM)** | Regression-based estimator: учим reward model, применяем к target actions |
| **Doubly Robust (DR)** | DM + IPS-correction; несмещённый если хоть один правильный |
| **Bias** | $E[\hat{V}] - V_{true}$ — систематическая ошибка |
| **Variance** | $Var(\hat{V})$ — разброс оценок |
| **RMSE** | $\sqrt{Bias^2 + Variance}$ — главная метрика качества estimator |
| **Clipping** | Ограничение extreme importance weights: $w = \min(w, C)$ для borьбы с variance |
| **Counterfactual A/B** | Выбор лучшей модели из кандидатов по offline-оценкам, без реального A/B |
| **Off-policy evaluation** | Синоним offline evaluation, эмфаз что target ≠ logging policy |

---

## 9. Скрипт защиты — Лабораторная 8

> Открой этот блок на втором мониторе. Идём по ячейкам ноутбука сверху вниз.

### Введение

> Это итоговая, восьмая лабораторная — **offline evaluation рекомендательных систем**. Принципиально отличается от предыдущих: мы не строим новую модель, а изучаем как **правильно оценивать** уже построенные.
>
> Главная проблема — selection bias в логах. В лабах 4-7 я использовал стандартный train/test split, но это не отвечает на главный продакшен-вопрос: «какая была бы метрика моей новой модели, если бы я её выкатил в прод вместо текущей системы?». Это **counterfactual question**, и для его решения нужны специальные estimators.

### 1. Загрузка и подготовка моделей

> Тот же датасет и фильтры что в лабах 4-7. Подготавливаю две модели: **SVD k=50** будет играть роль logging policy (старой системы, которая собирала логи), **Cascade Hybrid из лабы 6** — target policy (новой модели, которую оцениваю).
>
> Идея: представляю, что у меня в продакшене работал SVD, я его логи имею, а теперь хочу проверить cascade без выкатывания в прод. Это типичный production-сценарий.

### 2. Симуляция стохастической logging policy

> Делаю SVD **стохастической** через ε-soft: с вероятностью (1-ε=0.8) выбирает SVD top-10, с ε=0.2 — случайные 10 из top-100. Это даёт **известные propensities** $p(a|u)$ — критично для IPS-семейства оценщиков.
>
> Без стохастичности propensities были бы 1 для top-K и 0 для всего остального — IPS делил бы на ноль. В реальном продакшене всегда делают exploration через ε-soft или Thompson, специально чтобы потом можно было делать off-policy evaluation.

### 3. Ground truth

> Считаю **настоящую** Precision@10 cascade на полном test-set — это reference, с которым сравниваю estimators. **V(cascade) = 0.1217**, **V(logging) = 0.0838** (logging хуже потому что target — улучшение). В реальном продакшене этого числа нет, я знаю его только потому что у меня учебная задача с полным test-set.

### 4. Standard hold-out — baseline

> Это то, что я делал во всех лабах 4-7. Просто Precision@10 cascade на test-выборке.
>
> **V_holdout = 0.1217**, bias = 0.0000. Идеально, потому что использую те же данные. **Но это не counterfactual estimator** — в реальном продакшене мы не можем так считать новую модель, потому что у нас нет ground-truth ratings для всех её recommendations.

### 5. Replay (Li 2011) — простейший counterfactual

> Самый принципиальный подход. Иду по логам, для каждого юзера смотрю: какие из target actions совпали с logged actions. Считаю награду только по совпавшим, остальное игнорирую.
>
> **V_replay = 0.1443**, bias = +18.6%. Сильно переоценивает. Объяснение — selection bias: SVD logging уже фильтрует «relatively good» книги, и если cascade попадает в этот фильтр — это с большей вероятностью книги, которые юзер действительно высоко оценил. Replay считает только на этих positive matches, игнорируя «промахи» cascade на других книгах.

### 6. Direct Method (DM)

> Обучаю Ridge regression предсказывать reward (был ли rating ≥ 4) по features (популярность, средний rating, SVD prediction, content score, user mean). Применяю к target actions, получаю предсказанные награды.
>
> **V_DM = 0.1253**, bias = +3.0%. Очень хороший absolute estimate, низкая variance благодаря regression smoothing.

### 7. IPS — importance sampling

> Взвешиваю фактические награды из логов по 1/p(logged_action|user). Формально: $\hat{V} = \sum r \cdot p_{target}/p_{logging}$, где $p_{target}$ — uniform на top-K cascade, $p_{logging}$ — известная propensity из ε-soft SVD.
>
> **V_IPS = 0.1160**, bias = -4.6%. **Высокая variance** (0.0196 vs 0.0029 у DM) — стандартная проблема IPS, веса 1/p могут быть extreme. Clipping не помог, потому что у меня propensities не маленькие.

### 8. Doubly Robust (DR)

> Комбинация DM и IPS: базовый прогноз от DM плюс IPS-корректировка как residual. Несмещённый если хоть один компонент правильный.
>
> **V_DR = 0.1178**, bias = -3.2%. Variance близка к IPS (residual доминирует), но bias меньше. Это **production-стандарт** в Netflix, Meta, Yandex.

### 9. Bootstrap bias/variance анализ

> 100 итераций × 500 юзеров. Главная метрика RMSE = √(Bias² + Variance).
>
> | Estimator | RMSE |
> |---|---|
> | Hold-out | 0.0054 |
> | **DM** | **0.0049** (лучший!) |
> | Replay | 0.0233 |
> | IPS | 0.0206 |
> | DR | 0.0203 |
>
> **DM имеет лучший RMSE среди counterfactual estimators**. Но это absolute level. Дальше — главное.

### 10. Counterfactual A/B — главный результат

> Это **самое практичное применение** offline evaluation: выбрать лучшую модель из кандидатов **по логам без A/B-теста**. Сравниваю cascade vs content.
>
> **Truth**: V(content) = 0.1285 > V(cascade) = 0.1217. Winner — content.
>
> | Estimator | Cascade | Content | Winner | Correct? |
> |---|---|---|---|---|
> | Hold-out | 0.1217 | 0.1285 | CONTENT | ✓ |
> | Replay | 0.1443 | 0.3804 | CONTENT | ✓ |
> | **DM** | 0.1253 | 0.1141 | **CASCADE** | **✗** |
> | **IPS** | 0.1160 | 0.0426 | **CASCADE** | **✗** |
> | **DR** | 0.1178 | 0.1216 | **CONTENT** | **✓** |
>
> **DM провалился, IPS провалился, DR справился!** Это и есть главный аргумент защиты: **низкий RMSE не равен правильному ranking**. DM имел лучший RMSE, но при выборе между двумя моделями ошибся. DR с худшим RMSE правильно выбрал winner. В продакшене ranking важнее absolute level — нужно знать какая модель лучше, а не точное Precision.

### 11. Интерпретация результатов

> **Почему DM провалил winner-selection:** regression model дрейфует к logging distribution. Хорошо предсказывает absolute level одной модели, плохо различает две похожие.
>
> **Почему IPS провалил:** content делает совсем другие рекомендации чем SVD logging, overlap минимальный, IPS теряется на mismatch.
>
> **Почему DR работает:** DM даёт правильное направление, IPS-residual корректирует, ranking сохраняется.

### 12. Выводы

> 1. **5 классических offline estimators** реализованы и сравнены через bootstrap.
> 2. **DR — production-стандарт.** Низкий-средний RMSE и правильное ranking — лучшая комбинация.
> 3. **DM имеет лучший RMSE absolute**, но проваливает relative ranking. Опасно использовать для выбора между моделями.
> 4. **IPS нестабилен** при mismatch policies — стандартная проблема, требует tricks (clipping, switching).
> 5. **Replay простой, но biased** — переоценивает target из-за selection on matched positives.
> 6. **В продакшене:** stochastic logging для propensities, DR как default estimator, A/B только финального кандидата после offline screening.

---

## 10. Чеклист подготовки

- [ ] Прогон ноутбука актуален
- [ ] Знать главные цифры: V_true = 0.1217, DM RMSE 0.0049 (лучший), DR RMSE 0.0203
- [ ] **Помнить главный результат:** DR правильно выбрал winner в Cascade vs Content, DM и IPS ошиблись
- [ ] Уметь объяснить разницу bias vs variance простыми словами
- [ ] Знать формулу DR: DM-baseline + IPS-correction-residual
- [ ] Готов к вопросу «зачем стохастический logging» (для пропенсити IPS)
- [ ] Готов к вопросу «почему важен ranking важнее absolute estimate»

---

## 11. Возможные провалы

**Провал 1: «У вас DM имеет лучший RMSE, значит DM — лучший estimator.»**
> Ответ: «RMSE — это **absolute accuracy**. В продакшене обычно важно **ranking** — какая модель лучше, не точные числа. Я показал в counterfactual A/B (раздел 10), что DM **проваливает relative ranking**: выбирает Cascade вместо Content, хотя Content лучше. DR с худшим RMSE правильно выбирает winner. Это **главный вывод работы** — RMSE одной policy и точность ranking двух policies — разные критерии. DR оптимизирует второе.»

**Провал 2: «Hold-out у вас тоже выбрал правильно — зачем DR?»**
> Ответ: «Hold-out у меня работает потому что у меня **есть полный test-set** — учебная ситуация. В реальном продакшене test-set с готовыми ratings для всех (user, recommendation) пар не существует. Можно либо: 1) дождаться A/B-теста (дорого, медленно), 2) использовать off-policy estimators (DR). Hold-out — это и есть симуляция A/B-теста на учебных данных. DR — то что можно делать **до** A/B.»

**Провал 3: «У вас IPS unclipped и clipped одинаковые. Зачем тогда clipping?»**
> Ответ: «У меня clipping не сработал, потому что propensities в моей ε-soft SVD умеренные (минимум 0.05). В продакшене propensities могут быть крайне маленькие (10^-6 для редких action в большом каталоге), и тогда weight = 1/p = 10^6 — это убивает variance. Clipping ограничивает максимальный вес, спасая variance ценой небольшого bias. Я показал, что у меня clipping не нужен — это положительный для моего setup, но в большом catalog без clipping IPS неюзабельный.»

**Провал 4: «Replay имеет bias +18%, какая в нём польза?»**
> Ответ: «Replay — это **исторически первый** counterfactual estimator (Li, 2011). Имеет нулевой bias **в теории** при определённых условиях (uniform sampling). На практике bias возникает из selection on matched positives. Replay полезен как **conceptual baseline** и в задачах с big match rate (когда target и logging часто совпадают). У меня overlap небольшой → большой bias. На задачах где target — это маленький tweak logging, Replay работает хорошо.»

**Провал 5: «А если бы logging policy была чисто случайной (uniform random)?»**
> Ответ: «Тогда propensities были бы равномерные 1/N для всех action, IPS бы работал идеально (теоретически unbiased, малый variance). Это золотой стандарт offline evaluation. Но в продакшене random logging policy неприемлема — она даст ужасный UX. Поэтому используют **ε-soft версии хороших policies**: основное время хорошие рекомендации (UX OK), малая доля случайности (propensities ненулевые). Это compromise — у меня ε=0.2, что даёт сильное explore для оценки, но в проде обычно ε=0.05-0.1.»

**Провал 6: «Что если оценщик дал V_target > V_logging — точно ли target лучше?»**
> Ответ: «Не обязательно. У меня IPS дал V_target=0.116 vs V_logging=0.084 — разница 0.032, но это с variance 0.02. **Statistical significance** требует bootstrap CI: 95% CI у IPS примерно [0.08, 0.15], что **пересекается** с V_logging. Это значит "недостаточно данных для уверенного вывода". В продакшене всегда смотрят CI offline estimator, и если они пересекаются с логом — пускают A/B-тест для финальной проверки. Раздел 12 ноутбука с bootstrap-визуализацией показывает эти распределения.»
