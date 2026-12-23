# Where the agent's commands run. No network at run time.  docker build -t codeowners-box:0.1 box
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends git ripgrep jq patch tree less procps && rm -rf /var/lib/apt/lists/* \
    && useradd -u 1000 -m -d /home/dev -s /bin/bash dev
COPY gh /usr/local/bin/gh
RUN chmod 755 /usr/local/bin/gh
USER dev
ENV HOME=/home/dev LANG=C.UTF-8 PAGER=cat GIT_PAGER=cat
WORKDIR /work/repo
