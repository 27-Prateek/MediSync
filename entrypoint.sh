#!/bin/bash
echo "Waiting for Ollama to be ready..."
until curl -s http://ollama:11434/api/tags > /dev/null 2>&1; do
    sleep 2
done
echo "Ollama is ready!"

echo "Pulling Mistral Nemo model..."
curl -s -X POST http://ollama:11434/api/pull \
  -H "Content-Type: application/json" \
  -d '{"name": "mistral-nemo:12b-instruct-2407-q4_K_M"}' | tail -1

echo "Starting MediSync..."
streamlit run app/main.py --server.port=8501 --server.address=0.0.0.0