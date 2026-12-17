# pinned -- newer minicondas may install weird pythons or other things
FROM continuumio/miniconda3:25.1.1-0
WORKDIR /elv

# pin cpython version, and keep conda from overriding it
RUN conda create -n mlpod -y "pkgs/main::python=3.8.20" && \
    echo "pkgs/main::python 3.8.20" >> /opt/conda/envs/mlpod/conda-meta/pinned

RUN apt-get update && apt-get install -y build-essential && apt-get install -y ffmpeg

RUN conda run -n mlpod conda install -y cudatoolkit=10.1 cudnn=7 nccl
RUN conda run -n mlpod conda install -y -c conda-forge ffmpeg-python

# Create the SSH directory and set correct permissions
RUN mkdir -p /root/.ssh && chmod 700 /root/.ssh

# Add GitHub to known_hosts to bypass host verification
RUN ssh-keyscan -t rsa github.com >> /root/.ssh/known_hosts

COPY models ./models

RUN mkdir ocr
COPY setup.py .

# check if miniconda still managed to install some weirdo python
RUN /opt/conda/envs/mlpod/bin/python -c "import platform, sys; print(sys.version); assert platform.python_implementation() == 'CPython', platform.python_implementation()"

RUN /opt/conda/envs/mlpod/bin/pip install .

COPY ocr ./ocr
COPY config.yml run.py setup.py config.py .

ENTRYPOINT ["/opt/conda/envs/mlpod/bin/python", "run.py"]
