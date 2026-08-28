FROM python:3.11-slim

RUN groupadd -r algorithm && useradd -m --no-log-init -r -g algorithm algorithm

RUN mkdir -p /opt/algorithm /input /output \
    && chown -R algorithm:algorithm /opt/algorithm /input /output

WORKDIR /opt/algorithm

# Install lightweight CPU PyTorch wheel (~800 MB total container size)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY --chown=algorithm:algorithm requirements.txt /opt/algorithm/
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=algorithm:algorithm process.py /opt/algorithm/
COPY --chown=algorithm:algorithm checkpoints/ /opt/algorithm/checkpoints/

USER algorithm

ENTRYPOINT ["python", "-m", "process"]
