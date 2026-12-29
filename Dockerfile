# Set up a MoDaCor data processing server container
# Build:
#   podman build . -t modacor
# Run, for debugging, seeing the log output:
#   podman run -it --rm -p 8700:8700 modacor

# Use official lightweight Python image
FROM python:3.14-slim
# uv installs MoDaCor from the committed lock file
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

ARG TZ
# Set the environment variable for non-interactive installation
ENV DEBIAN_FRONTEND=noninteractive
# Set the timezone by given argument
ENV TZ=${TZ}

# Install build deps, then runtime deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*

# create the data mount point
WORKDIR /mnt/vsi-db
# get the MoDaCor code
WORKDIR /app
COPY . /app

# Install MoDaCor and the server extra from uv.lock into /app/.venv, with the
# image's Python and without the development groups
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never
RUN uv sync --locked --no-dev --no-editable --extra server
ENV PATH="/app/.venv/bin:$PATH"

# Expose port
EXPOSE 8700

# Run the app with Uvicorn
CMD ["uvicorn", "modacor.server.serve:main", "--factory", "--host", "0.0.0.0", "--port", "8700"]
