# GPT-OSS Chatbot with vLLM - Complete Setup Guide

This guide will help you build and deploy a high-performance open-source GPT chatbot using vLLM for inference acceleration.

## 🎯 Features

- **High Performance**: vLLM provides 14-24x higher throughput than HuggingFace Transformers
- **Streaming Support**: Real-time response streaming with SSE
- **OpenAI Compatible**: Drop-in replacement for OpenAI API
- **Production Ready**: Docker, Kubernetes, monitoring, and scaling support
- **Modern UI**: Responsive web interface with real-time chat
- **Multiple Models**: Support for various open-source language models

## 📋 Prerequisites

### Hardware Requirements
- **GPU**: NVIDIA GPU with at least 8GB VRAM (recommended: RTX 3080 or better)
- **RAM**: 16GB+ system RAM
- **Storage**: 50GB+ free space for models

### Software Requirements
- Docker & Docker Compose
- NVIDIA Container Toolkit
- Python 3.8+ (for local development)
- CUDA 11.8+ drivers

## 🚀 Quick Start

### 1. Clone and Setup

```bash
# Create project directory
mkdir vllm-chatbot && cd vllm-chatbot

# Save the provided files:
# - vllm_server.py
# - chatbot.html  
# - requirements.txt
# - docker-compose.yml
# - Dockerfile
# - nginx.conf
# - deploy.sh

# Make deploy script executable
chmod +x deploy.sh
```

### 2. Environment Configuration

Create `.env` file:

```bash
# Model Configuration
MODEL_NAME=microsoft/DialoGPT-medium
MAX_MODEL_LEN=2048
GPU_MEMORY_UTILIZATION=0.8
TENSOR_PARALLEL_SIZE=1

# Server Configuration
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=INFO

# Docker Configuration  
DOCKER_IMAGE=vllm-chatbot:latest
```

### 3. Quick Deploy

```bash
# One-command deployment
./deploy.sh
```

This will:
- Build the Docker image
- Start vLLM server and Nginx
- Set up the web interface
- Perform health checks

### 4. Access Your Chatbot

- **Web Interface**: http://localhost
- **API Endpoint**: http://localhost/v1/chat/completions
- **Health Check**: http://localhost/health

## 🔧 Manual Setup

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Start the server
python vllm_server.py

# In another terminal, serve the frontend
python -m http.server 8080 --directory .
# Access at http://localhost:8080/chatbot.html
```

### Docker Deployment

```bash
# Build image
docker build -t vllm-chatbot .

# Run container
docker run -d \
  --name vllm-chatbot \
  --gpus all \
  -p 8000:8000 \
  -e MODEL_NAME=microsoft/DialoGPT-medium \
  vllm-chatbot
```

### Kubernetes Deployment

```bash
# Apply Kubernetes manifests
kubectl apply -f kubernetes.yaml

# Check deployment status
kubectl get pods -l app=vllm-chatbot
kubectl get services

# Port forward for testing
kubectl port-forward svc/vllm-chatbot-service 8000:8000
```

## 🎛️ Model Configuration

### Supported Models

Popular open-source models that work well:

```bash
# Conversational models
microsoft/DialoGPT-medium
microsoft/DialoGPT-large
facebook/blenderbot-400M-distill

# General purpose models  
HuggingFaceH4/zephyr-7b-beta
microsoft/DialoGPT-small
OpenAssistant/oasst-sft-4-pythia-12b-epoch-3.5

# Code-focused models
WizardLM/WizardCoder-Python-7B-V1.0
codellama/CodeLlama-7b-Instruct-hf
```

### Changing Models

Update your configuration:

```bash
# In .env file
MODEL_NAME=HuggingFaceH4/zephyr-7b-beta
MAX_MODEL_LEN=4096
```

Or set environment variable:

```bash
export MODEL_NAME="facebook/blenderbot-400M-distill"
./deploy.sh
```

## ⚙️ Advanced Configuration

### Performance Tuning

```bash
# For multi-GPU setups
export TENSOR_PARALLEL_SIZE=2
export CUDA_VISIBLE_DEVICES=0,1

# Memory optimization
export GPU_MEMORY_UTILIZATION=0.9
export MAX_MODEL_LEN=1024

# Enable quantization (requires specific model support)
export QUANTIZATION=awq
```

### Production Settings

```bash
# Use production server
python production.py

# With Gunicorn (alternative)
gunicorn -w 1 -k uvicorn.workers.UvicornWorker production:prod_app \
  --bind 0.0.0.0:8000 \
  --timeout 300
```

## 📊 Monitoring and Scaling

### Health Checks

```bash
# Basic health check
curl http://localhost:8000/health

# Detailed status
curl http://localhost:8000/v1/models
```

### Metrics (Production)

The production server includes Prometheus metrics:

```bash
# View metrics
curl http://localhost:8000/metrics

# Key metrics:
# - vllm_requests_total
# - vllm_request_duration_seconds  
# - vllm_generation_duration_seconds
```

### Scaling Considerations

1. **Vertical Scaling**: Increase GPU memory, use larger models
2. **Model Optimization**: Use quantized models, adjust context length
3. **Load Balancing**: Deploy multiple instances behind a load balancer
4. **Caching**: Implement response caching for common queries

## 🛠️ API Usage

### cURL Examples

```bash
# Simple chat completion
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ],
    "temperature": 0.7,
    "max_tokens": 150
  }'

# Streaming response
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Tell me a story"}
    ],
    "stream": true,
    "temperature": 0.8
  }'
```

### Python Client

```python
import openai

# Configure client (OpenAI-compatible)
client = openai.OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="dummy"  # Not used but required
)

# Chat completion
response = client.chat.completions.create(
    model="gpt-oss",
    messages=[
        {"role": "user", "content": "Hello!"}
    ],
    temperature=0.7,
    max_tokens=150
)

print(response.choices[0].message.content)
```

## 🔒 Security Considerations

### Production Security

1. **API Rate Limiting**: Configured in Nginx
2. **CORS**: Adjust origins in production
3. **HTTPS**: Add SSL certificates to Nginx
4. **Authentication**: Implement API key validation
5. **Input Validation**: Sanitize user inputs

### Environment Variables for Security

```bash
# Add to .env
TRUSTED_HOSTS=your-domain.com,api.your-domain.com
CORS_ORIGINS=https://your-frontend.com
API_KEY_REQUIRED=true
```

## 🐛 Troubleshooting

### Common Issues

**GPU Out of Memory**
```bash
# Reduce GPU memory utilization
export GPU_MEMORY_UTILIZATION=0.6
export MAX_MODEL_LEN=1024
```

**Model Loading Fails**
```bash
# Check model name and availability
export MODEL_NAME=microsoft/DialoGPT-small
# Ensure HuggingFace token for private models
export HF_TOKEN=your_token_here
```

**Docker Permission Issues**
```bash
# Add user to docker group
sudo usermod -aG docker $USER
newgrp docker
```

### Debug Mode

```bash
# Enable debug logging
export LOG_LEVEL=DEBUG
python vllm_server.py
```

### Resource Monitoring

```bash
# Monitor GPU usage
nvidia-smi -l 1

# Monitor container resources
docker stats vllm-chatbot

# Check logs
docker logs -f vllm-chatbot
```

## 📈 Performance Benchmarks

Typical performance (RTX 4090, DialoGPT-medium):

- **Throughput**: ~50 tokens/second
- **Latency**: ~200ms first token
- **Memory Usage**: ~6GB GPU RAM
- **Concurrent Users**: 10-20 (depending on query complexity)

## 🔄 Updates and Maintenance

### Updating Models

```bash
# Pull latest model
docker exec vllm-chatbot python -c "
from transformers import AutoModel
AutoModel.from_pretrained('microsoft/DialoGPT-medium', force_download=True)
"

# Restart service
docker-compose restart vllm-chatbot
```

### Backup and Recovery

```bash
# Backup model cache
docker run --rm -v vllm-chatbot_model-cache:/data -v $(pwd):/backup ubuntu tar czf /backup/models.tar.gz /data

# Restore
docker run --rm -v vllm-chatbot_model-cache:/data -v $(pwd):/backup ubuntu tar xzf /backup/models.tar.gz -C /
```

## 🤝 Contributing

Feel free to submit issues and pull requests to improve this setup!

## 📄 License

This project is open source. Check individual model licenses for usage restrictions.