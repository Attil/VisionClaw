FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libzbar0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py tools_extra.py ./
# Model files (VAD etc.) download at first start unless prefetched here.
RUN python main.py download-files || true
CMD ["python", "main.py", "start"]
