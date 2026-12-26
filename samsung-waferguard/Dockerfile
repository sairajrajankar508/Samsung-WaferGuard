FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY waferguard ./waferguard
RUN pip install --no-cache-dir -e .
COPY configs ./configs
EXPOSE 8000
CMD ["uvicorn", "waferguard.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
