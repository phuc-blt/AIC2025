# Use official FastAPI base image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install FastAPI and Uvicorn
RUN pip install --no-cache-dir fastapi uvicorn[standard]

# Copy app code
COPY app /app

# Run the server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8594"]
