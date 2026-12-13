# Лабораторная работа № 6

## Виртуальные топологии в MPI. Оптимизация коммуникаций

[Отчёт с результатами, графиками и ответами на контрольные вопросы](report.md)

| Параметр | Значение |
|---|---|
| Дисциплина | Параллельные вычисления |
| Студент | Юрьев Илья |
| Группа | ПИН-м-о-26-1 |
| Среда измерений | Windows 11 Pro · Python 3.12.4 · Intel MPI 2021.19.2 |

## Структура проекта

| Путь | Содержимое |
|---|---|
| [src/demo.py](src/demo.py) | Ранги, координаты, соседи и сумма массивов |
| [src/torus.py](src/torus.py) | Декартова сетка, кольцевой обмен и метод сопряжённых градиентов |
| [src/check.py](src/check.py) | Проверки на каждом процессе по NumPy |
| [reference](reference) и [lab05](lab05) | Версии из ЛР 03 и ЛР 05 для сравнения |
| [src/measure.py](src/measure.py) | Создание матриц, замеры времени решения и вызовов MPI |
| [src/exchange.py](src/exchange.py) | Сравнение двух способов суммирования в одной строке |
| [src/analyze.py](src/analyze.py) | Обработка CSV и построение графиков |
| [report](report) | Первичные данные, таблицы и графики |

## Подготовка

Команды выполняются в PowerShell из корня проекта. Для Intel MPI желательно выбрать путь к окружению без кириллицы. Подходит окружение предыдущей работы с теми же зависимостями.

```powershell
$venv = "$env:LOCALAPPDATA\mpi-lab06"
py -3.12 -m venv $venv
& "$venv\Scripts\python.exe" -m pip install -r requirements.txt
$env:Path = "$venv\Scripts;$venv\Library\bin;$env:Path"
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:I_MPI_FABRICS = 'shm'
$env:I_MPI_PIN = '0'
$env:I_MPI_WAIT_MODE = '1'
```

## Демонстрация и проверка

```powershell
mpiexec -n 9 python -m src.demo
foreach ($p in 1,4,9,16) {
    mpiexec -n $p python -m mpi4py -m src.check
    if ($LASTEXITCODE) { throw "Ошибка проверки p=$p" }
}
```

На девяти процессах в последнем столбце каждой строки должна получиться сумма `[36, 45]`. [Пример вывода](report/neighbours.txt). Для неквадратного числа процессов программа завершает работу с кодом 2.

## Эксперименты

Чтобы построить графики и таблицы по имеющимся измерениям, достаточно команды `python -m src.analyze`. Для новой серии с заменой исходных CSV используются команды ниже.

```powershell
foreach ($p in 1,4,9,16) {
    mpiexec -n $p python -m mpi4py -m src.measure
    if ($LASTEXITCODE) { throw "Ошибка замера p=$p" }
}
foreach ($p in 4,9,16) {
    mpiexec -n $p python -m mpi4py -m src.exchange
    if ($LASTEXITCODE) { throw "Ошибка обмена p=$p" }
}
python -m src.analyze
```

В файлах `p*.csv` режим `solve` содержит время решения в секундах, `mpi` — время внутри измеряемых операций MPI в отдельном запуске. В `exchange*.csv` записаны микросекунды на одну операцию. Скрипт обновляет [сводные показатели](report/metrics.csv), [таблицу решателей](report/table.md), [таблицу обменов](report/exchange.md) и графики. Текст отчёта относится к исходной серии.
