
# 1. Use Python 3.12 as the base image
FROM python:3.12-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy dependency file
COPY requirements.txt .

# 4. Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy application code
COPY app/ ./app/

# 6. Copy trained ML model
COPY models/ ./models/

# 7. Copy reference dataset for data drift monitoring
COPY monitoring/reference_data.csv ./monitoring/reference_data.csv

# 8. Create monitoring directory
RUN mkdir -p ./monitoring

# 9. Expose API port
EXPOSE 8000

# 10. Start FastAPI application
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
