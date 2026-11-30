FROM python:3.11-slim
WORKDIR /srv
COPY 05_service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY 05_service/ /srv/
COPY 02_training/data/fire_points_irkutsk_2016_2025.csv /training/fire_points_irkutsk_2016_2025.csv
COPY 02_training/data/weather_irkutsk_daily.csv /training/weather_irkutsk_daily.csv
ENV LD_TRAINING_DATA=/training
EXPOSE 8000
CMD ["uvicorn","backend.app.main:app","--host","0.0.0.0","--port","8000"]