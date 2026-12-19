# ==============================================================================
# ШАБЛОН ДЛЯ МОДУЛЯ А
# Основано на Лекциях 1–4 и задании «Профиль активности»
# Разбить на ячейки ноутбука по строкам "# --- ЯЧЕЙКА N"
# Места "# >>> ЗАМЕНИТЬ" — подставить реальные имена столбцов после Ячейки 1
# ==============================================================================

# --- ЯЧЕЙКА 0: окружение, воспроизводимость, содержание (Лекция 1, шаг 0)
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler
from sklearn.impute import KNNImputer
import os
import zipfile

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Фиксация версий (для воспроизводимости по Лекции 1)
import sklearn
print("pandas:", pd.__version__)
print("numpy:", np.__version__)
print("scikit-learn:", sklearn.__version__)
print("SEED:", SEED)

# Содержание работы (TOC):
# 1.1 Загрузка данных и первичный анализ
# 1.2 Создание структуры данных для итогового набора полей
# 1.3 Разбиение на train/test и обоснование
# 1.4 Предобработка: удаление «лестницы», дубликаты, пропуски, выбросы, категории
# 1.5 Описание структуры данных и таблица описательных статистик
# 1.6 Сохранение data.zip и отчёт

# --- ЯЧЕЙКА 1: загрузка и первичный осмотр (п. 1.1)
data = pd.read_csv('data.csv')
labels = pd.read_csv('labels.csv')

print("Форма data:", data.shape)
print("Форма labels:", labels.shape)
print("\nСтолбцы data:\n", data.columns.tolist())
print("\nСтолбцы labels:\n", labels.columns.tolist())

display(data.head())
display(labels.head())
data.info()
labels.info()

print("\nУникальные значения в labels (первые 20):")
for col in labels.columns:
    print(col, "->", labels[col].unique()[:20])

# --- ЯЧЕЙКА 2: сборка итогового датафрейма (п. 1.2)
df = data.copy()

# >>> ЗАМЕНИТЬ: имя столбца с целевой меткой в labels.csv
target_col_in_labels = 'activity'   # например: 'activity', 'label', 'target'
df['target'] = labels[target_col_in_labels].values

# Если строки не совпадают по порядку и есть общий ID — использовать merge:
# >>> ЗАМЕНИТЬ: имя общего столбца ID
# df = data.merge(labels, on='subject_id', how='inner')
# df = df.rename(columns={target_col_in_labels: 'target'})

print("Целевые классы:\n", df['target'].value_counts())
print("\nСтолбцы итогового df:\n", df.columns.tolist())
print("\nПропуски в df (только где > 0):\n", df.isnull().sum()[df.isnull().sum() > 0])

# --- ЯЧЕЙКА 3: удаление активности «подъём по лестнице» (п. 1.4)
# >>> ЗАМЕНИТЬ: посмотреть value_counts выше и вписать точное имя класса
stairs_names = [
    'upstairs', 'climbing_stairs', 'stairs', 'climbing stairs',
    'Upstairs', 'Stairs', 'подъем по лестнице', 'подъём по лестнице'
]
before = len(df)
mask = df['target'].isin(stairs_names)
print("Найдено строк с лестницей (точное совпадение):", mask.sum())
if mask.sum() == 0:
    # Поиск по подстроке, если точное имя отличается
    mask = df['target'].astype(str).str.lower().str.contains('лестниц|stair|up', na=False)
    print("Найдено строк с лестницей (по подстроке):", mask.sum())
df = df[~mask].copy()
print(f"Удалено: {before - len(df)}. Осталось: {len(df)}")

# Удаление строк с пустым target (Лекция 2: target не восстанавливаем!)
before = len(df)
df = df[df['target'].notna()].copy()
print("Удалено строк с NaN в target:", before - len(df))

# --- ЯЧЕЙКА 4: дубликаты (п. 1.4)
before = len(df)
df = df.drop_duplicates().copy()
print(f"Удалено дубликатов: {before - len(df)}. Осталось: {len(df)}")

# --- ЯЧЕЙКА 5: train/test split (п. 1.3) — ДО всех расчётов!
# >>> ЗАМЕНИТЬ: если есть ID испытуемого — вписать имя, иначе None
group_col = None   # например: 'subject_id', 'user_id', 'id'

if group_col is not None and group_col in df.columns:
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, te_idx = next(gss.split(df, groups=df[group_col]))
    train, test = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
    print("Использовано GroupShuffleSplit по", group_col)
else:
    train, test = train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=df['target']
    )
    print("Использовано train_test_split со stratify")

print("Train:", train.shape, "Test:", test.shape)
print("\nДоли классов в train:\n", train['target'].value_counts(normalize=True))
print("\nДоли классов в test:\n", test['target'].value_counts(normalize=True))

# --- ЯЧЕЙКА 6: анализ и обработка пропусков (Лекция 2, п. 1.4)
exclude = ['target'] + ([group_col] if group_col else [])
num_cols = train.select_dtypes(include=[np.number]).columns.drop(exclude, errors='ignore').tolist()
cat_cols = train.select_dtypes(exclude=[np.number]).columns.drop(exclude, errors='ignore').tolist()

print("Числовые столбцы:", num_cols)
print("Категориальные столбцы:", cat_cols)

# Доля пропусков в train и test
miss_train = train.isnull().mean()
miss_test  = test.isnull().mean()
print("\nДоля пропусков в train (>0):\n", miss_train[miss_train > 0].sort_values(ascending=False))
print("\nДоля пропусков в test (>0):\n", miss_test[miss_test > 0].sort_values(ascending=False))

# Правило Лекции 2: >50–70% пропусков -> признак неинформативен, отбрасываем
drop_cols = miss_train[miss_train > 0.5].index.tolist()
if drop_cols:
    print("Отбрасываем признаки с >50% пропусков:", drop_cols)
    train = train.drop(columns=drop_cols)
    test  = test.drop(columns=drop_cols)
    num_cols = [c for c in num_cols if c not in drop_cols]
    cat_cols = [c for c in cat_cols if c not in drop_cols]

# Правило Лекции 2: строки с большой концентрацией пропусков -> удалить
feature_cols_train = [c for c in train.columns if c not in exclude]
row_miss_ratio = train[feature_cols_train].isnull().mean(axis=1)
bad_idx = row_miss_ratio[row_miss_ratio > 0.5].index
print("Удаляем строки train с >50% пропусков:", len(bad_idx))
train = train.drop(index=bad_idx).copy()

# Заполнение числовых: медиана train (устойчива к выбросам)
for col in num_cols:
    if col in train.columns:
        med = train[col].median()
        train[col] = train[col].fillna(med)
        test[col]  = test[col].fillna(med)

# Заполнение категориальных: мода train (или 'NaN' как отдельная категория по Лекции 2)
for col in cat_cols:
    if col in train.columns:
        mode_vals = train[col].mode()
        mode_val = mode_vals[0] if not mode_vals.empty else 'NaN'
        train[col] = train[col].fillna(mode_val)
        test[col]  = test[col].fillna(mode_val)

print("Пропуски после обработки train:", train.isnull().sum().sum())
print("Пропуски после обработки test:", test.isnull().sum().sum())

# Альтернатива по Лекции 2 — машинное заполнение (KNNImputer / MICE):
# from sklearn.experimental import enable_iterative_imputer
# from sklearn.impute import IterativeImputer
# imp = KNNImputer(n_neighbors=5)
# train[num_cols] = imp.fit_transform(train[num_cols])  # fit ТОЛЬКО на train!
# test[num_cols]  = imp.transform(test[num_cols])

# --- ЯЧЕЙКА 7: анализ выбросов + описательные статистики (Лекции 3, 4; п. 1.5)
desc = train[num_cols].describe().T
desc['missing_train'] = train[num_cols].isnull().sum()
desc['missing_test']  = test[num_cols].isnull().sum()
desc['dtype'] = train[num_cols].dtypes
display(desc)

# Boxplot первых 5 числовых признаков для визуального поиска выбросов (Лекция 3)
if len(num_cols) > 0:
    plt.figure(figsize=(12, 4))
    train[num_cols[:5]].boxplot(rot=45)
    plt.title("Boxplot числовых признаков (train) — поиск выбросов")
    plt.tight_layout()
    plt.show()

# Проверка правила IQR (Лекция 3)
print("\nЧисло потенциальных выбросов по правилу IQR (train):")
for col in num_cols:
    q1 = train[col].quantile(0.25)
    q3 = train[col].quantile(0.75)
    iqr = q3 - q1
    outliers = ((train[col] < q1 - 1.5 * iqr) | (train[col] > q3 + 1.5 * iqr)).sum()
    print(f"  {col}: {outliers} ({outliers / len(train) * 100:.2f}%)")

# --- ЯЧЕЙКА 8: генерация признаков (Лекция 4, п. 1.2/1.4)
# Правило: генерируем с запасом, неинформативные отсеются позже.
# ВАЖНО: все формулы/границы — только на train (утечка данных!).

# 1) Отношение двух числовых признаков (формула прикладной области / арифметика)
if len(num_cols) >= 2:
    c1, c2 = num_cols[0], num_cols[1]
    train[f'{c1}_div_{c2}'] = train[c1] / (train[c2] + 1e-9)
    test[f'{c1}_div_{c2}']  = test[c1]  / (test[c2]  + 1e-9)

# 2) Логарифмическое преобразование для положительных скошенных признаков (Лекция 4)
if len(num_cols) >= 1:
    c1 = num_cols[0]
    if (train[c1] >= 0).all() and (test[c1] >= 0).all():
        train[f'log_{c1}'] = np.log1p(train[c1])
        test[f'log_{c1}']  = np.log1p(test[c1])

# 3) Интервальные признаки (Лекция 4): границы по train через qcut
if len(num_cols) >= 1:
    c1 = num_cols[0]
    try:
        _, bins = pd.qcut(train[c1], q=4, retbins=True, duplicates='drop')
        train[f'{c1}_bin'] = pd.cut(train[c1], bins=bins, include_lowest=True)
        test[f'{c1}_bin']  = pd.cut(test[c1],  bins=bins, include_lowest=True)
        cat_cols.append(f'{c1}_bin')
    except Exception as e:
        print("qcut пропущен:", e)

# 4) Агрегация по группе, если есть group_col (Лекция 4, панельные данные)
if group_col is not None and group_col in train.columns and len(num_cols) >= 1:
    c1 = num_cols[0]
    grp_mean = train.groupby(group_col)[c1].transform('mean')
    train[f'{c1}_group_mean'] = grp_mean
    # Для test используем средние из train (чтобы не было утечки)
    map_mean = train.groupby(group_col)[c1].mean()
    test[f'{c1}_group_mean'] = test[group_col].map(map_mean).fillna(train[c1].median())

print("Сгенерированные признаки готовы.")

# --- ЯЧЕЙКА 9: скалирование (Лекция 4, п. 1.4)
# Решение о скалировании — на основе df.describe() (Ячейка 7).
# Если есть выбросы (max сильно > 75%) -> RobustScaler; иначе можно StandardScaler.
num_cols_all = train.select_dtypes(include=[np.number]).columns.drop(exclude, errors='ignore').tolist()

scaler = RobustScaler()  # устойчив к выбросам (медиана и IQR)
train[num_cols_all] = scaler.fit_transform(train[num_cols_all])  # fit ТОЛЬКО на train!
test[num_cols_all]  = scaler.transform(test[num_cols_all])

print("Скалирование выполнено (RobustScaler, fit только на train).")
display(train[num_cols_all].describe().T[['mean', 'std', 'min', '50%', 'max']].head())

# --- ЯЧЕЙКА 10: кодирование категориальных признаков (Лекция 2, п. 1.4)
# Обновляем список категориальных колонок (могли добавиться интервальные)
cat_cols_final = train.select_dtypes(exclude=[np.number]).columns.drop(exclude, errors='ignore').tolist()
print("Категориальные столбцы для кодирования:", cat_cols_final)

for col in cat_cols_final:
    n_cat = train[col].nunique(dropna=True)
    print(f"{col}: {n_cat} категорий")
    if n_cat > 10:
        print("  ВНИМАНИЕ: >10 категорий -> One-Hot даст проклятие размерности (Лекция 2)")

# One-Hot Encoding + выравнивание колонок train/test
if len(cat_cols_final) > 0:
    train = pd.get_dummies(train, columns=cat_cols_final, drop_first=True)
    test  = pd.get_dummies(test,  columns=cat_cols_final, drop_first=True)
    test  = test.reindex(columns=train.columns, fill_value=0)

print("Итоговый размер train:", train.shape)
print("Итоговый размер test:", test.shape)
display(train.head())

# --- ЯЧЕЙКА 11: сохранение данных в data.zip (п. 1.6)
os.makedirs('processed', exist_ok=True)
train.to_csv('processed/train_processed.csv', index=False)
test.to_csv('processed/test_processed.csv', index=False)

with zipfile.ZipFile('data.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
    zf.write('processed/train_processed.csv', arcname='train_processed.csv')
    zf.write('processed/test_processed.csv',  arcname='test_processed.csv')

print("Готово! Создан data.zip с train_processed.csv и test_processed.csv")
print("Файлы в processed:", os.listdir('processed'))
