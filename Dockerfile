# Small official Python image
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime library
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the libraries first, so Docker can reuse this layer when only the code changes
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# The API code and the saved model (no training data is needed to serve)
COPY src/ src/
COPY api.py .
COPY model/ model/

# Run as a normal user, not root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]