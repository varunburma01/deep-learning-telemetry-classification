FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install -r requirements.txt
RUN python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
RUN useradd --create-home --uid 10001 appuser
COPY --chown=appuser:appuser . .
RUN mkdir -p /app/results && chown appuser:appuser /app/results
USER appuser
CMD ["sh", "-c", "exec python train.py"]
