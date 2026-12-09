# Практическое задание простройте систему мониторинга

### Задание:
 
1. Возьмите датасет, например, sklearn.datasets.fetch_openml("credit-g")
2. Обучите модель, например, CatBoost
3. Сымитируйте дрифт, например:
    *  Добавьте сдвиг в age: +5 лет
    *  Измените распределение целевых классов
4. Запустите evidently → найдите дрифт
5. Посчитайте fairness по sex
6. Экспортируйте F1 в Prometheus → настройте алерт

### Запуск

1. main.ipynb
2. docker compose -f .\task\monitoring\docker-compose.yml up -d


### Prometheus

Prometheus запускается в Docker и доступен по адресу [http://localhost:9090]. Ядро Jupyter запускает экспортёр на [http://localhost:8000/metrics]. Из контейнера Prometheus обращается к экспортёру по адресу `http://host.docker.internal:8000/metrics` и забирает метрики каждые 15 секунд.
