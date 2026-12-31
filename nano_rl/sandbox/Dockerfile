# tiny sandbox image , stdlib python only , runs as a non root user
FROM python:3.12-slim
RUN useradd --create-home --uid 10001 sandbox
WORKDIR /app
COPY sandbox_server.py .
USER sandbox
EXPOSE 8100
CMD ["python", "-u", "sandbox_server.py", "8100", "0.0.0.0"]
