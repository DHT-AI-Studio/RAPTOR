FROM python:3.11-slim

WORKDIR /service

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY inventory.yaml mapping.example.csv ./

# A one-shot tool, not a service: `docker run --rm ... raptor/data-migration:<ver> run --dry-run ...`
USER nobody
WORKDIR /work
ENV PYTHONPATH=/service
ENTRYPOINT ["python", "-m", "app"]
CMD ["--help"]
