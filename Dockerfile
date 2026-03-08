# Autonomous GPU Inference Runtime Jarvis
# Multi-stage Dockerfile for API and Frontend

# ============== Python Backend ==============
FROM python:3.11-slim as backend

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    curl \
    git \
    libopenblas-dev \
    liblapack-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt requirements.txt

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ src/
COPY models/ models/ 2>/dev/null || true

# Create directories for runtime data
RUN mkdir -p /app/.memory /app/.registry /app/logs

# Set environment variables
ENV PYTHONPATH=/app
ENV CUDA_VISIBLE_DEVICES=0

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the API server
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]


# ============== Node.js Frontend ==============
FROM node:20-alpine as frontend

WORKDIR /frontend

# Copy package files
COPY frontend/package.json frontend/package-lock.json* ./

# Install dependencies (if package.json exists)
RUN if [ -f package.json ]; then npm ci; else echo "No package.json, skipping npm install"; fi

# Copy frontend source
COPY frontend/ src/
COPY frontend/src/ src/pages/

# Build frontend
RUN if [ -f package.json ]; then npm run build; else echo "No build script"; fi


# ============== Combined Production Image ==============
FROM python:3.11-slim as production

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    nginx \
    && rm -rf /var/lib/apt/lists/*

# Copy Python dependencies
COPY --from=backend /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=backend /usr/local/bin/uvicorn /usr/local/bin/uvicorn

# Copy application code
COPY src/ src/
COPY models/ models/ 2>/dev/null || true

# Copy frontend build
COPY --from=frontend /frontend/dist /app/frontend/dist 2>/dev/null || true

# Create directories
RUN mkdir -p /app/.memory /app/.registry /app/logs /app/static

# Copy nginx config
COPY <<EOF /etc/nginx/nginx.conf
events { worker_connections 1024; }
http {
    server {
        listen 80;
        
        location /api/ {
            proxy_pass http://127.0.0.1:8000;
            proxy_set_header Host \$host;
            proxy_set_header X-Real-IP \$remote_addr;
        }
        
        location /health {
            proxy_pass http://127.0.0.1:8000/health;
        }
        
        location / {
            root /app/frontend/dist;
            try_files \$uri /index.html;
        }
    }
}
EOF

# Expose ports
EXPOSE 80 8000

# Start script
COPY <<EOF /app/start.sh
#!/bin/bash
# Start API server in background
uvicorn src.main:app --host 127.0.0.1 --port 8000 &
# Start nginx
exec nginx -g 'daemon off;'
EOF

RUN chmod +x /app/start.sh

CMD ["/app/start.sh"]
