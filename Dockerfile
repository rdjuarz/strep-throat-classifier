FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY setup.py .
COPY strep_lib/ strep_lib/
RUN pip install -e .

COPY prepare_data.py .
COPY experiments/ experiments/
COPY configs/ configs/
COPY eda/ eda/
COPY augmented/ augmented/

ENV PYTHONUNBUFFERED=1
