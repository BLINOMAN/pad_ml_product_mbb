# ДЗ №5: веб-демо

HTML/JavaScript и FastAPI-прокси в отдельном контейнере: drag-and-drop PNG/JPEG,
топ-5 с процентами, имя/версия модели, test-примеры и понятные ошибки.
Фронтенд обращается только к HTTP-обёртке ДЗ №4. Тестируется обработка ошибок.
Скриншоты реальных запусков см. в reports/screenshots/ и README.

![Сценарий 1](https://raw.githubusercontent.com/BLINOMAN/pad_ml_product_mbb/homework-5-demo/reports/screenshots/01-prediction.png)
![Сценарий 2](https://raw.githubusercontent.com/BLINOMAN/pad_ml_product_mbb/homework-5-demo/reports/screenshots/02-prediction.png)
![Сценарий 3](https://raw.githubusercontent.com/BLINOMAN/pad_ml_product_mbb/homework-5-demo/reports/screenshots/03-prediction.png)
![Сценарий 4](https://raw.githubusercontent.com/BLINOMAN/pad_ml_product_mbb/homework-5-demo/reports/screenshots/04-prediction.png)
![Сценарий 5](https://raw.githubusercontent.com/BLINOMAN/pad_ml_product_mbb/homework-5-demo/reports/screenshots/05-api-unavailable.png)

Фактическая проверка: 10000 test через API; accuracy=0.4026 и macro-F1=0.39420744
совпали с обучением, delta loss около 3e-8. Нагрузка: 1000 запросов для каждого
из 1/2/5/10 workers, 0 ошибок; таблица и условия в reports/load_test.md.
