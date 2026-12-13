FROM mcr.microsoft.com/azureml/curated/ai-ml-automl-dnn:37

RUN pip install fastapi==0.115.0 uvicorn==0.30.1

COPY ./traffic-iot-model/traffic-forecasting-model/ ./model/
COPY app.py .

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]