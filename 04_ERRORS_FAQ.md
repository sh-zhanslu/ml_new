# Частые ошибки и как их исправить

## KeyError: 'column_name'
Причина: неправильное имя столбца.
Фикс: посмотреть `data.columns.tolist()` / `labels.columns.tolist()` в Ячейке 1
и подставить точное имя в место `# >>> ЗАМЕНИТЬ`.

## ValueError: could not convert string to float
Причина: в числовом столбце остались строки (например '?' или пробелы).
Фикс: `df[col] = pd.to_numeric(df[col], errors='coerce')` до обработки пропусков.

## ValueError: Input contains NaN (в скейлере)
Причина: скейлер получил NaN.
Фикс: сначала обработать пропуски (Ячейка 6), потом скалировать (Ячейка 9).

## ValueError: y contains previously unseen labels (в stratify)
Причина: слишком редкий класс при stratify.
Фикс: убрать stratify или объединить редкие классы.

## get_dummies даёт разные колонки в train и test
Фикс: `test = test.reindex(columns=train.columns, fill_value=0)`.

## Лестница не удалилась
Фикс: вывести `df['target'].unique()` и посмотреть точное написание класса,
добавить его в `stairs_names` в Ячейке 3.

## FileNotFoundError: data.csv
Фикс: проверить, что ноутбук лежит в той же папке, что и csv; либо указать
полный путь в `pd.read_csv(...)`.

## GroupShuffleSplit не работает
Фикс: проверить, что `group_col` реально есть в `df.columns`.
Если ID испытуемого нет — оставить `group_col = None`, сработает train_test_split.

## Warning: проклятие размерности после One-Hot
Причина: признак с >10 категориями (Лекция 2).
Фикс: либо объединить редкие категории, либо использовать Label/Target-кодирование.

## qcut выдаёт ошибку
Причина: много одинаковых значений / дубликаты границ.
Фикс: параметр `duplicates='drop'` (уже стоит в шаблоне) или заменить на `pd.cut`
с ручными границами.
