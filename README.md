# Сегментация данных буровой установки

Презентация: `Сегментация данных буровой установки.pdf`. Результат: `submission.csv` (ID точки и класс от 1 до 9, 180 901 точка).

## Запуск

Исходный файл `hakhathon_data.xlsx` в репозиторий не входит, положите его рядом с кодом.

```
pip install -r requirements.txt
python run.py hakhathon_data.xlsx
```

Команда создаёт `submission.csv` и `classes.csv`.

Для сравнения методов, проверок и графиков, по порядку:

```
python prepare_raw.py hakhathon_data.xlsx
python features.py
python compare.py
python experiments1.py
python figures.py
python slide_figs.py
python sensor_figs.py
```

## Файлы

- `clean.py`: очистка данных
- `features.py`: признаки
- `cluster.py`: кластеризация и сглаживание
- `run.py`: весь расчёт целиком
- `compare.py`: сравнение KMeans, GMM и HMM, вывод в `compare_result.txt`
- `experiments1.py`: проверка устойчивости, вывод в `experiments_result.txt`
- `figures.py`, `slide_figs.py`, `sensor_figs.py`, `plotstyle.py`: графики для презентации
- `classes.csv`: описание классов
