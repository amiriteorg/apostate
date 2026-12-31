FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
RUN useradd -m -u 1000 reader
WORKDIR /home/reader/app
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.16.0+cpu' -r requirements.txt
RUN chown reader:reader /home/reader/app
USER reader
ENV HOME=/home/reader
COPY --chown=reader . .
RUN python download.py
ENV HF_HUB_OFFLINE=1
CMD ["gunicorn", "app:create_app()", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "2", "--timeout", "180"]
