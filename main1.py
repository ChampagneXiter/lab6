import numpy as np

# ============================================================
# ЭТАП 1: Загрузка и подготовка типов
# ============================================================
print("=" * 60)
print("ЭТАП 1: Загрузка и подготовка типов")
print("=" * 60)

# Загрузка CSV
raw = np.genfromtxt(
    "data_variant_43.csv",
    delimiter=",",
    skip_header=1,
    dtype=None,
    encoding="utf-8"
)

# Структурированный dtype
dtype = np.dtype([
    ("ts",     np.int32),
    ("lot_id", np.int16),
    ("occ",    np.float32),
    ("rate",   np.float32),
    ("viol",   np.uint8),
    ("entry",  np.uint16),
])

# Собираем структурированный массив вручную
n_rows = len(raw)
data = np.zeros(n_rows, dtype=dtype)

data["ts"]     = np.array([r[0] for r in raw], dtype=np.int32)
data["lot_id"] = np.array([r[1] for r in raw], dtype=np.int16)
data["viol"]   = np.array([r[4] for r in raw], dtype=np.uint8)
data["entry"]  = np.array([r[5] for r in raw], dtype=np.uint16)

# occ и rate — могут быть nan
def safe_float(arr):
    result = np.empty(len(arr), dtype=np.float32)
    for i, v in enumerate(arr):
        try:
            result[i] = float(v)
        except:
            result[i] = np.nan
    return result

data["occ"]  = safe_float([r[2] for r in raw])
data["rate"] = safe_float([r[3] for r in raw])

# Количество строк и объём памяти
print(f"Количество строк:      {n_rows}")
print(f"Объём памяти (байты):  {data.nbytes}")
print(f"Объём памяти (МБайты): {data.nbytes / 1024 / 1024:.4f}")

# Подсчёт NaN и Inf
for field in ["occ", "rate"]:
    col = data[field].astype(np.float64)
    nan_count = np.sum(np.isnan(col))
    inf_count = np.sum(np.isinf(col))
    total_bad = nan_count + inf_count
    pct = total_bad / n_rows * 100
    print(f"\nПоле '{field}':")
    print(f"  NaN: {nan_count}, Inf: {inf_count}, Итого: {total_bad} ({pct:.2f}%)")
    if pct > 3:
        print(f"  ⚠️  ПРЕДУПРЕЖДЕНИЕ: доля аномалий > 3%!")

# Сохранение
np.save("stage1_data.npy", data)
print("\n✅ Этап 1 завершён. Сохранено: stage1_data.npy")


# ============================================================
# ЭТАП 2: Векторизованная фильтрация и очистка
# ============================================================
print("\n" + "=" * 60)
print("ЭТАП 2: Фильтрация и очистка")
print("=" * 60)

# --- Аномалии ---
# occ вне [0, 100] или nan
mask_occ_bad = (data["occ"] < 0) | (data["occ"] > 100) | np.isnan(data["occ"])
# rate < 0 или nan
mask_rate_bad = (data["rate"] < 0) | np.isnan(data["rate"])
# entry — выбросы выше 99%
p99_entry = np.nanpercentile(data["entry"].astype(np.float64), 99)
mask_entry_bad = data["entry"] > p99_entry

mask_any_bad = mask_occ_bad | mask_rate_bad | mask_entry_bad

print(f"Строк с аномалиями occ:   {np.sum(mask_occ_bad)} ({np.sum(mask_occ_bad)/n_rows*100:.2f}%)")
print(f"Строк с аномалиями rate:  {np.sum(mask_rate_bad)} ({np.sum(mask_rate_bad)/n_rows*100:.2f}%)")
print(f"Строк с аномалиями entry: {np.sum(mask_entry_bad)} ({np.sum(mask_entry_bad)/n_rows*100:.2f}%)")
print(f"Всего строк с аномалиями: {np.sum(mask_any_bad)} ({np.sum(mask_any_bad)/n_rows*100:.2f}%)")

# --- Очистка ---
# occ: nan → среднее, потом clip [0, 100]
occ_mean = np.nanmean(data["occ"])
data["occ"] = np.where(np.isnan(data["occ"]), occ_mean, data["occ"])
data["occ"] = np.clip(data["occ"], 0.0, 100.0)

# rate: nan → 0, отрицательные → 0
data["rate"] = np.where(np.isnan(data["rate"]), 0.0, data["rate"])
data["rate"] = np.where(data["rate"] < 0, 0.0, data["rate"])

# entry: clip по 99%
data["entry"] = np.clip(
    data["entry"].astype(np.float32), 0, p99_entry
).astype(np.uint16)

print(f"\n99-й перцентиль entry: {p99_entry:.1f}")
print("✅ Очистка выполнена")

np.save("stage2_data.npy", data)
print("✅ Этап 2 завершён. Сохранено: stage2_data.npy")


# ============================================================
# ЭТАП 3А: Группировка + Нормализация
# ============================================================
print("\n" + "=" * 60)
print("ЭТАП 3: Группировка и Z-score нормализация")
print("=" * 60)

groups, inverse = np.unique(data["lot_id"], return_inverse=True)
n_groups = len(groups)
print(f"Количество групп (lot_id): {n_groups}")

# Мощность каждой группы
group_counts = np.bincount(inverse)

# Среднее occ и макс rate по группам
group_mean_occ  = np.zeros(n_groups, dtype=np.float32)
group_max_rate  = np.zeros(n_groups, dtype=np.float32)
group_std_occ   = np.zeros(n_groups, dtype=np.float32)

for i in range(n_groups):
    mask = inverse == i
    group_mean_occ[i] = np.mean(data["occ"][mask])
    group_max_rate[i] = np.max(data["rate"][mask])
    group_std_occ[i]  = np.std(data["occ"][mask])
    print(f"  lot_id={groups[i]:4d} | "
          f"count={group_counts[i]:5d} | "
          f"mean_occ={group_mean_occ[i]:6.2f}% | "
          f"max_rate={group_max_rate[i]:7.2f}₽ | "
          f"std_occ={group_std_occ[i]:6.2f}")

# Z-score нормализация occ по группам
occ_norm = np.zeros(n_rows, dtype=np.float32)
for i in range(n_groups):
    mask = inverse == i
    mu  = group_mean_occ[i]
    std = group_std_occ[i]
    std_safe = std if std > 1e-8 else 1e-8
    occ_norm[mask] = (data["occ"][mask] - mu) / std_safe

# Новый dtype с полем occ_norm
dtype2 = np.dtype([
    ("ts",       np.int32),
    ("lot_id",   np.int16),
    ("occ",      np.float32),
    ("rate",     np.float32),
    ("viol",     np.uint8),
    ("entry",    np.uint16),
    ("occ_norm", np.float32),
])

data2 = np.zeros(n_rows, dtype=dtype2)
for field in ["ts", "lot_id", "occ", "rate", "viol", "entry"]:
    data2[field] = data[field]
data2["occ_norm"] = occ_norm

np.save("stage3_data.npy", data2)
print("\n✅ Этап 3 завершён. Сохранено: stage3_data.npy")


# ============================================================
# ЭТАП 3Б: Скользящее окно и разница
# ============================================================
print("\n" + "=" * 60)
print("ЭТАП 3Б: Скользящее среднее и np.diff")
print("=" * 60)

k = 25
occ_arr  = data2["occ"].astype(np.float64)
rate_arr = data2["rate"].astype(np.float64)

# Скользящее среднее через кумулятивную сумму O(N)
cumsum = np.cumsum(np.insert(occ_arr, 0, 0))
moving_avg_full = (cumsum[k:] - cumsum[:-k]) / k

# Дополняем первые k-1 значений через np.pad
moving_avg = np.pad(
    moving_avg_full,
    (k - 1, 0),
    mode="constant",
    constant_values=np.nan
)
print(f"Скользящее среднее occ (k={k}): первые значения NaN={k-1}")

# np.diff rate → тарифная динамика
rate_diff = np.diff(rate_arr)
# Дополняем до исходной длины
rate_diff_padded = np.pad(rate_diff, (1, 0), mode="constant", constant_values=0)

print(f"np.diff rate: min={rate_diff.min():.2f}, max={rate_diff.max():.2f}, "
      f"mean={rate_diff.mean():.4f}")

# Добавляем новые поля в массив
dtype3 = np.dtype([
    ("ts",         np.int32),
    ("lot_id",     np.int16),
    ("occ",        np.float32),
    ("rate",       np.float32),
    ("viol",       np.uint8),
    ("entry",      np.uint16),
    ("occ_norm",   np.float32),
    ("occ_mavg",   np.float32),
    ("rate_diff",  np.float32),
])

data3 = np.zeros(n_rows, dtype=dtype3)
for field in ["ts", "lot_id", "occ", "rate", "viol", "entry", "occ_norm"]:
    data3[field] = data2[field]
data3["occ_mavg"]  = moving_avg.astype(np.float32)
data3["rate_diff"] = rate_diff_padded.astype(np.float32)

np.save("stage3b_data.npy", data3)
print("✅ Этап 3Б завершён. Сохранено: stage3b_data.npy")


# ============================================================
# ЭТАП 4: Feature Engineering
# ============================================================
print("\n" + "=" * 60)
print("ЭТАП 4: Создание производных признаков")
print("=" * 60)

occ_f   = data3["occ"].astype(np.float64)
rate_f  = data3["rate"].astype(np.float64)
entry_f = data3["entry"].astype(np.float64)
viol_f  = data3["viol"].astype(np.float64)

# Признак 1: revenue = occ/100 * rate * entry
# Примерная выручка парковки за замер
revenue = (occ_f / 100.0) * rate_f * entry_f
# Защита от Inf/NaN
revenue = np.where(np.isfinite(revenue), revenue, 0.0)
print(f"revenue: min={revenue.min():.2f}, max={revenue.max():.2f}, "
      f"mean={revenue.mean():.2f}")

# Признак 2: viol_rate = viol / (entry + 1e-8)
# Доля нарушений на въезд
viol_rate = viol_f / np.where(entry_f > 0, entry_f, 1e-8)
# Заменяем Inf/NaN на медиану
med_viol_rate = np.median(viol_rate[np.isfinite(viol_rate)])
viol_rate = np.where(np.isfinite(viol_rate), viol_rate, med_viol_rate)
print(f"viol_rate: min={viol_rate.min():.4f}, max={viol_rate.max():.4f}, "
      f"mean={viol_rate.mean():.4f}")

# Добавляем поля
dtype4 = np.dtype([
    ("ts",         np.int32),
    ("lot_id",     np.int16),
    ("occ",        np.float32),
    ("rate",       np.float32),
    ("viol",       np.uint8),
    ("entry",      np.uint16),
    ("occ_norm",   np.float32),
    ("occ_mavg",   np.float32),
    ("rate_diff",  np.float32),
    ("revenue",    np.float32),
    ("viol_rate",  np.float32),
])

data4 = np.zeros(n_rows, dtype=dtype4)
for field in ["ts", "lot_id", "occ", "rate", "viol", "entry",
              "occ_norm", "occ_mavg", "rate_diff"]:
    data4[field] = data3[field]
data4["revenue"]   = revenue.astype(np.float32)
data4["viol_rate"] = viol_rate.astype(np.float32)

np.save("stage4_data.npy", data4)
print("✅ Этап 4 завершён. Сохранено: stage4_data.npy")


# ============================================================
# ЭТАП 5: Условная агрегация по группам
# ============================================================
print("\n" + "=" * 60)
print("ЭТАП 5: Условная агрегация по группам")
print("=" * 60)

# Условие: высокая занятость (occ > 70%) — часы пик
# Для каждой парковки считаем статистики только по таким записям
result_table = np.zeros((n_groups, 3), dtype=np.float64)
# Колонки: [lot_id, mean_occ_peak, median_occ_peak]

print(f"{'lot_id':>8} | {'count_peak':>10} | "
      f"{'mean_occ':>9} | {'median_occ':>10} | {'p90_occ':>8}")
print("-" * 55)

for i in range(n_groups):
    mask_group = inverse == i
    mask_peak  = data4["occ"] > 70.0
    mask_cond  = mask_group & mask_peak  # составная маска без цикла

    result_table[i, 0] = groups[i]

    if np.sum(mask_cond) > 0:
        occ_peak = data4["occ"][mask_cond].astype(np.float64)
        mean_val   = np.mean(occ_peak)
        median_val = np.median(occ_peak)
        p90_val    = np.percentile(occ_peak, 90)
        result_table[i, 1] = mean_val
        result_table[i, 2] = median_val
        print(f"{groups[i]:>8} | {np.sum(mask_cond):>10} | "
              f"{mean_val:>9.2f} | {median_val:>10.2f} | {p90_val:>8.2f}")
    else:
        print(f"{groups[i]:>8} | {'нет данных':>10}")

np.save("stage5_result.npy", result_table)
print("\n✅ Этап 5 завершён. Сохранено: stage5_result.npy")


# ============================================================
# ЭТАП 6: Лаговые признаки и анализ временных сдвигов
# ============================================================
print("\n" + "=" * 60)
print("ЭТАП 6: Лаговые признаки")
print("=" * 60)

occ_curr = data4["occ"].astype(np.float64)

# Лаг-1: предыдущее значение occ
occ_lag1 = np.roll(occ_curr, 1)
occ_lag1[0] = np.nan   # граничный элемент

# Разница: текущий - предыдущий
occ_lag_diff = occ_curr - occ_lag1
occ_lag_diff[0] = 0.0  # граничный элемент

# Доля записей где выросло/упало
valid_mask = np.arange(n_rows) > 0
grew  = np.sum(occ_lag_diff[valid_mask] > 0)
fell  = np.sum(occ_lag_diff[valid_mask] < 0)
same  = np.sum(occ_lag_diff[valid_mask] == 0)
total_valid = np.sum(valid_mask)

print(f"Выросло:      {grew:6d} ({grew/total_valid*100:.2f}%)")
print(f"Упало:        {fell:6d} ({fell/total_valid*100:.2f}%)")
print(f"Не изменилось:{same:6d} ({same/total_valid*100:.2f}%)")

# np.sign + np.unique для распределения знаков
signs = np.sign(occ_lag_diff[valid_mask]).astype(np.int8)
unique_signs, sign_counts = np.unique(signs, return_counts=True)
print("\nРаспределение знаков разницы:")
for s, c in zip(unique_signs, sign_counts):
    label = {-1: "Падение", 0: "Без изменений", 1: "Рост"}.get(int(s), "?")
    print(f"  {label:>15}: {c:6d}")

# Добавляем поля
dtype6 = np.dtype([
    ("ts",          np.int32),
    ("lot_id",      np.int16),
    ("occ",         np.float32),
    ("rate",        np.float32),
    ("viol",        np.uint8),
    ("entry",       np.uint16),
    ("occ_norm",    np.float32),
    ("occ_mavg",    np.float32),
    ("rate_diff",   np.float32),
    ("revenue",     np.float32),
    ("viol_rate",   np.float32),
    ("occ_lag1",    np.float32),
    ("occ_lag_diff",np.float32),
])

data6 = np.zeros(n_rows, dtype=dtype6)
for field in ["ts", "lot_id", "occ", "rate", "viol", "entry",
              "occ_norm", "occ_mavg", "rate_diff", "revenue", "viol_rate"]:
    data6[field] = data4[field]
data6["occ_lag1"]     = occ_lag1.astype(np.float32)
data6["occ_lag_diff"] = occ_lag_diff.astype(np.float32)

np.save("stage6_data.npy", data6)
print("\n✅ Этап 6 завершён. Сохранено: stage6_data.npy")


# ============================================================
# ЭТАП 7: Групповая робастная замена выбросов (IQR)
# ============================================================
print("\n" + "=" * 60)
print("ЭТАП 7: Робастная замена выбросов по IQR")
print("=" * 60)

occ_clean = data6["occ"].copy().astype(np.float64)
total_replaced = 0

print(f"{'lot_id':>8} | {'Q1':>6} | {'Q3':>6} | "
      f"{'IQR':>6} | {'lower':>7} | {'upper':>7} | {'replaced':>8}")
print("-" * 65)

for i in range(n_groups):
    mask  = inverse == i
    vals  = occ_clean[mask]
    vals_sorted = np.sort(vals)

    q1 = np.percentile(vals_sorted, 25)
    q3 = np.percentile(vals_sorted, 75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    median_g = np.median(vals_sorted)

    # Маска выбросов внутри группы
    outlier_mask = mask & ((occ_clean < lower) | (occ_clean > upper))
    n_replaced = np.sum(outlier_mask)
    total_replaced += n_replaced

    # Замена на медиану группы
    occ_clean = np.where(outlier_mask, median_g, occ_clean)

    print(f"{groups[i]:>8} | {q1:>6.2f} | {q3:>6.2f} | "
          f"{iqr:>6.2f} | {lower:>7.2f} | {upper:>7.2f} | {n_replaced:>8}")

print(f"\nВсего заменено: {total_replaced} "
      f"({total_replaced/n_rows*100:.2f}% от всех записей)")

data6["occ"] = occ_clean.astype(np.float32)
np.save("stage7_data.npy", data6)
print("✅ Этап 7 завершён. Сохранено: stage7_data.npy")


# ============================================================
# ЭТАП 8: Проверка согласованности
# ============================================================
print("\n" + "=" * 60)
print("ЭТАП 8: Проверка логической целостности")
print("=" * 60)

# Правило 1: occ должна быть в [0, 100]
mask_rule1 = (data6["occ"] < 0) | (data6["occ"] > 100)

# Правило 2: rate не может быть отрицательным
mask_rule2 = data6["rate"] < 0

# Правило 3: если occ == 0, въездов быть не должно (entry > 0 — нарушение)
mask_rule3 = (data6["occ"] == 0) & (data6["entry"] > 0)

# Правило 4: viol не может превышать entry (нарушений не может быть
#             больше чем въездов)
mask_rule4 = data6["viol"].astype(np.uint16) > data6["entry"]

# Составная маска
mask_violations = mask_rule1 | mask_rule2 | mask_rule3 | mask_rule4

print(f"Нарушение rule1 (occ∉[0,100]):       {np.sum(mask_rule1):6d} "
      f"({np.sum(mask_rule1)/n_rows*100:.2f}%)")
print(f"Нарушение rule2 (rate<0):             {np.sum(mask_rule2):6d} "
      f"({np.sum(mask_rule2)/n_rows*100:.2f}%)")
print(f"Нарушение rule3 (occ=0 & entry>0):   {np.sum(mask_rule3):6d} "
      f"({np.sum(mask_rule3)/n_rows*100:.2f}%)")
print(f"Нарушение rule4 (viol>entry):         {np.sum(mask_rule4):6d} "
      f"({np.sum(mask_rule4)/n_rows*100:.2f}%)")
print(f"Всего нарушений:                      {np.sum(mask_violations):6d} "
      f"({np.sum(mask_violations)/n_rows*100:.2f}%)")

# Исправление: rate < 0 → 0
data6["rate"] = np.where(mask_rule2, 0.0, data6["rate"])
# occ вне диапазона → clip
data6["occ"] = np.clip(data6["occ"], 0.0, 100.0)
# entry при occ=0 → 0
data6["entry"] = np.where(
    mask_rule3,
    np.uint16(0),
    data6["entry"]
)

np.save("stage8_data.npy", data6)
print("✅ Этап 8 завершён. Сохранено: stage8_data.npy")


# ============================================================
# ЭТАП 9: Частотный анализ и сжатие редких категорий
# ============================================================
print("\n" + "=" * 60)
print("ЭТАП 9: Частотный анализ lot_id")
print("=" * 60)

lot_ids = data6["lot_id"]
unique_lots, lot_counts = np.unique(lot_ids, return_counts=True)

threshold = n_rows * 0.01  # 1% от всех записей
rare_mask = lot_counts < threshold
rare_lots = unique_lots[rare_mask]

print(f"Всего уникальных lot_id: {len(unique_lots)}")
print(f"Порог редкости (1%):     {threshold:.0f} записей")
print(f"Редких lot_id:           {np.sum(rare_mask)}")

if len(rare_lots) > 0:
    print(f"Редкие lot_id: {rare_lots}")
    # Заменяем редкие lot_id на 0 (OTHER)
    is_rare = np.isin(lot_ids, rare_lots)
    lot_ids_fixed = np.where(is_rare, np.int16(0), lot_ids)
    data6["lot_id"] = lot_ids_fixed
    print(f"Заменено записей: {np.sum(is_rare)} → lot_id=0 (OTHER)")
else:
    print("Редких категорий не найдено (все lot_id встречаются ≥1%)")

# Итоговое распределение
unique_final, counts_final = np.unique(data6["lot_id"], return_counts=True)
print(f"\nИтоговое распределение lot_id:")
print(f"{'lot_id':>8} | {'count':>8} | {'%':>6}")
print("-" * 28)
for lid, cnt in zip(unique_final, counts_final):
    label = "OTHER" if lid == 0 else str(lid)
    print(f"{label:>8} | {cnt:>8} | {cnt/n_rows*100:>6.2f}%")

np.save("stage9_final.npy", data6)
print("\n✅ Этап 9 завершён. Сохранено: stage9_final.npy")

print("\n" + "=" * 60)
print("✅ ВСЕ ЭТАПЫ ВЫПОЛНЕНЫ УСПЕШНО")
print("=" * 60)