FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

ENV WHISPER_MODEL=large-v3-turbo WHISPER_DEVICE=cpu WHISPER_COMPUTE=int8 \
    ALHAY_NO_BACKUP=1 ALHAY_NO_SYNC_LOOP=1
# Download the speech model while building, so the first report doesn't wait for it
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('large-v3-turbo', device='cpu', compute_type='int8')"

COPY --chown=user . .
RUN mkdir -p var
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
