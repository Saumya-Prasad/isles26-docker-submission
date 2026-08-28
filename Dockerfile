FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

RUN groupadd -r algorithm && useradd -m --no-log-init -r -g algorithm algorithm

RUN mkdir -p /opt/algorithm /input /output \
    && chown -R algorithm:algorithm /opt/algorithm /input /output

WORKDIR /opt/algorithm

COPY --chown=algorithm:algorithm requirements.txt /opt/algorithm/
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=algorithm:algorithm process.py /opt/algorithm/
COPY --chown=algorithm:algorithm checkpoints/ /opt/algorithm/checkpoints/

USER algorithm

ENTRYPOINT ["python", "-m", "process"]
