# Use a lightweight Python image
FROM python:3.11-slim

# Install system dependencies and Supervisor
RUN apt-get update && apt-get install -y \
    supervisor \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory
WORKDIR /app

# Copy requirements and install
# Note: Since you are using 'uv' locally, we'll export to requirements.txt
# or just install the packages directly for the container.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY . .

# Create log directory for supervisor
RUN mkdir -p /var/log/

# Hugging Face Spaces uses port 7860 by default
EXPOSE 7860

# Command to start Supervisor
CMD ["/usr/bin/supervisord", "-c", "/app/supervisord.conf"]