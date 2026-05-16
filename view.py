import numpy as np

# Загружаем финальный массив
data = np.load("stage9_final.npy")

print("=" * 60)
print("ИНФОРМАЦИЯ О МАССИВЕ")
print("=" * 60)
print(f"Количество строк: {len(data)}")
print(f"Поля: {data.dtype.names}")
print(f"Объём памяти: {data.nbytes / 1024 / 1024:.2f} МБ")

print("\n" + "=" * 60)
print("ПЕРВЫЕ 10 СТРОК")
print("=" * 60)
print(f"{'ts':>12} {'lot_id':>8} {'occ':>7} {'rate':>8} "
      f"{'viol':>5} {'entry':>6} {'revenue':>10} {'viol_rate':>10}")
print("-" * 75)
for row in data[:10]:
    print(f"{row['ts']:>12} {row['lot_id']:>8} {row['occ']:>7.2f} "
          f"{row['rate']:>8.2f} {row['viol']:>5} {row['entry']:>6} "
          f"{row['revenue']:>10.2f} {row['viol_rate']:>10.4f}")

print("\n" + "=" * 60)
print("ПОСЛЕДНИЕ 10 СТРОК")
print("=" * 60)
print(f"{'ts':>12} {'lot_id':>8} {'occ':>7} {'rate':>8} "
      f"{'viol':>5} {'entry':>6} {'revenue':>10} {'viol_rate':>10}")
print("-" * 75)
for row in data[-10:]:
    print(f"{row['ts']:>12} {row['lot_id']:>8} {row['occ']:>7.2f} "
          f"{row['rate']:>8.2f} {row['viol']:>5} {row['entry']:>6} "
          f"{row['revenue']:>10.2f} {row['viol_rate']:>10.4f}")

print("\n" + "=" * 60)
print("БАЗОВАЯ СТАТИСТИКА")
print("=" * 60)
for field in ["occ", "rate", "viol", "entry", "revenue", "viol_rate"]:
    col = data[field].astype(np.float64)
    print(f"\n{field}:")
    print(f"  min    = {np.min(col):>12.4f}")
    print(f"  max    = {np.max(col):>12.4f}")
    print(f"  mean   = {np.mean(col):>12.4f}")
    print(f"  median = {np.median(col):>12.4f}")
    print(f"  std    = {np.std(col):>12.4f}")