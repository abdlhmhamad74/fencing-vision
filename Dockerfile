FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
# servers have no screen -> headless OpenCV; matplotlib is only for training
RUN sed -i 's/^opencv-python==/opencv-python-headless==/; /matplotlib/d' requirements.txt \
    && pip install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p uploads frames database
ENV FV_LIGHT=1 HOST=0.0.0.0 FV_SECRET_KEY=change-me
EXPOSE 10000
CMD ["python", "app.py"]
