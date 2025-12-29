#!/bin/sh
#
docker run -d \
  -p 3000:8080 \
  --name open-webui \
  -v open-webui-data:/app/backend/data \
  -e OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1 \
  -e OPENAI_API_KEY=EMPTY \
  --add-host=host.docker.internal:host-gateway \
  ghcr.io/open-webui/open-webui:main
