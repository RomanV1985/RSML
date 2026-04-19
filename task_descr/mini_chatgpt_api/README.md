# Домашнее задание: Mini ChatGPT API

## Цель

Сделать небольшое OpenAI-подобное API Chat Completions поверх локальной LLM.
Внутри сервиса использовать модель, которая принимает обычный сырой текст (не chat-template).

## Стек

- FastAPI + Uvicorn (HTTP API)
- Pydantic (контракт запроса/ответа)
- transformers + torch (инференс модели)

## Установка

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Запуск

```bash
export API_KEY="super-secret-key"
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Swagger:

- <http://127.0.0.1:8000/docs>

## Пример API-запроса

```bash
curl -X POST "http://127.0.0.1:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: super-secret-key" \
  -d '{
    "model":"Qwen/Qwen2.5-1.5B",
    "messages":[
      {"role":"system","content":"Ты полезный ассистент"},
      {"role":"user","content":"Объясни, что такое REST API, в двух предложениях"}
    ],
    "temperature":0.7,
    "top_p":0.9,
    "max_tokens":120
  }'
```

## Задания

1. Сделать контракт запроса/ответа, похожий на OpenAI Chat Completions.
2. Поддержать параметры: `temperature`, `top_p`, `max_tokens`.
3. Добавить авторизацию по заголовку `X-API-Key` (ключ хранить в env переменной `API_KEY`).
4. Добавить преобразование `messages` в сырой текст перед вызовом модели.
5. Добавить базовую валидацию входа и аккуратную обработку ошибок.
6. Сравнить ответы модели на разных параметрах генерации.

## Задания со звездочкой

- `*` Сделать UI чата для вашего API (эту часть можно вайбкодить).
- `**` Реализовать кэширование ответов с TTL и отдельно разобраться, как работает `kv-cache` в LLM и чем он отличается от обычного application-cache.

## Правила выполнения

- Вайбкодинг разрешен только там, где это явно указано в задании.
- Если вайбкодинг использован в части задания без явного разрешения, проверяющий по своему усмотрению может снять баллы без обсуждения.
