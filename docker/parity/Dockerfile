# Scenario container of the original side for a parity run against the Harbor
# adapter.
#
# Same base image, packages and Git settings as the Harbor task images (the
# adapter's task-template/environment/Dockerfile), followed by the agent as
# Harbor installs it in the sandbox before the agent starts. Git LFS, ripgrep
# and procps are left out because the Harbor task images do not have them.
ARG BASE_IMAGE=python:3.12-slim-bookworm
FROM ${BASE_IMAGE}

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN git config --system user.name "vcs-agent" \
    && git config --system user.email "vcs@agent.takeover" \
    && git config --system core.editor "true" \
    && git config --system advice.detachedHead false \
    && git config --system safe.directory '*'

COPY install_agent.sh agent-toolchain.requirements.txt /tmp/agent/
RUN bash /tmp/agent/install_agent.sh /tmp/agent/agent-toolchain.requirements.txt \
    && rm -rf /tmp/agent

WORKDIR /usr/code
