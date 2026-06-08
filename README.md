# Создать виртуальное окружение

`python -m venv venv`

# Активировать

- Linux/macOS:
  `source venv/bin/activate`
- Windows:
  `venv\Scripts\activate`

# Установить зависимости

` pip install -r requirements.txt`

# Запуск

- сервер: `python server.py` (при первом запуске скачается датасет)

- клиент: `python client.py --client_id 0` 0 - идентификатор клиента

Больше примеров тут: https://github.com/flwrlabs/flower/tree/main/examples

Документация для знакомства: https://flower.ai/docs/framework/tutorial-series-what-is-federated-learning.html
