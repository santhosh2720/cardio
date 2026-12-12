FROM python:3.11-slim

WORKDIR /app

# Install lightweight CPU-only PyTorch first to keep the image small and fast
RUN pip install --no-cache-dir torch --index-url https://pytorch.org


# Copy requirements and install API & PDF libraries
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your AI engine, FastAPI backend, and trained model artifacts
COPY src/ ./src/
COPY api/ ./api/
COPY artifacts/ ./artifacts/

# Hugging Face Spaces requires apps to listen on port 7860
EXPOSE 7860

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
