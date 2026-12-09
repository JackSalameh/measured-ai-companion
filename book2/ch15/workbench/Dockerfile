# Container recipe for the chapter 15 helpdesk API (Measured AI, Volume II).
# Not built by the book's checks: the author's build environment has no container engine. See section 15.3.
# Build and run from the repository root:
#   docker build -f books/book2-systems/ch15/workbench/Dockerfile -t helpdesk-api:15 .
#   docker run --rm -p 8015:8015 helpdesk-api:15
# Pin the base image by digest as well (python:3.12-slim@sha256:...) once you have pulled it, so that a rebuild
# months later starts from the same bytes; a tag alone can be moved to a newer image.
FROM python:3.12-slim
WORKDIR /app
COPY books/book2-systems/ch15/workbench/requirements15.lock .
RUN python -m pip install --no-cache-dir -r requirements15.lock
COPY books/book2-systems ./books/book2-systems
WORKDIR /app/books/book2-systems/ch15/workbench
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
EXPOSE 8015
USER nobody
CMD ["python", "helpdesk_api.py", "--host", "0.0.0.0", "--port", "8015"]
