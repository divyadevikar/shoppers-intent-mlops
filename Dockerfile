FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

# Install required Linux library for XGBoost/LightGBM/OpenMP
RUN apt-get update && apt-get install -y \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p mlruns ml monitoring logs

EXPOSE 8000

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]