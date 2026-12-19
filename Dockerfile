FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml ./
COPY gateway ./gateway
RUN pip install --no-cache-dir .
ENV GATEWAY_CONFIG=/config/config.yaml
EXPOSE 8080
USER 1000
CMD ["python", "-m", "gateway"]
