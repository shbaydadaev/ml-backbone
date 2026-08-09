# ML Backbone — PyTorch-based image. Runs every demo in the repo.
#
# Build:            docker build -t ml-backbone .
# Run default demo: docker run --rm ml-backbone
# Run any module:   docker run --rm ml-backbone python -m reinforcement.dqn
# With a GPU:       docker run --rm --gpus all ml-backbone python -m generative_ai.diffusion.ddpm_toy
# Interactive:      docker run --rm -it ml-backbone bash

FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

# Layer-cache dependencies separately from source code
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Everything is run as `python -m package.module` from the repo root
ENV PYTHONPATH=/app

# Default demo: train the mini-GPT and sample Shakespeare
CMD ["python", "-m", "deep_learning.transformers.mini_transformer"]
