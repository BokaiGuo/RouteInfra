FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /opt/routeinfra

COPY pyproject.toml setup.py README.md LICENSE ./
COPY routeinfra ./routeinfra

RUN pip install --no-cache-dir '.[serve,controller]'

RUN useradd --create-home --uid 10001 routeinfra
USER routeinfra

EXPOSE 8080 8081

ENTRYPOINT ["routeinfra-controller"]
