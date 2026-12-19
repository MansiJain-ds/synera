FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt requirements-optional.txt ./
RUN pip install -r requirements.txt gunicorn psycopg2-binary
COPY . .
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=240s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:5000/healthz')" || exit 1
# one worker (in-memory live engine), eight threads. First start may rebuild the models (about 3 minutes) if scikit-learn differs.
CMD ["gunicorn", "-w", "1", "--threads", "8", "--timeout", "600", "-b", "0.0.0.0:5000", "wsgi:app"]
