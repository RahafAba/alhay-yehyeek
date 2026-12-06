FROM python:3.12-slim

RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user . .
USER user

ENV ALHAY_DATA=/tmp/alhay
CMD ["uvicorn", "app.collect:app", "--host", "0.0.0.0", "--port", "7860"]
