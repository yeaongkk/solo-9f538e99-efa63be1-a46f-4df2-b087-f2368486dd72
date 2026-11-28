FROM python:3.11-slim

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

EXPOSE 8000

# 启动命令由 docker compose 覆盖（worker-a / worker-b / gateway）
CMD ["uvicorn", "app.gateway:app", "--host", "0.0.0.0", "--port", "8000"]
