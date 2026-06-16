FROM python:3.11-slim

WORKDIR /app

# System deps occasionally needed by Pillow/faiss wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Build the demo catalog and index at image build time
RUN python scripts/build_catalog.py && python scripts/build_index.py

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
