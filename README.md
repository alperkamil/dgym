# ∂gym: Differentiable Gym Environments for Reinforcement Learning with Customizable Formal Task Specifications
`∂gym` is a differentiable reinforcement learning environment supporting customizable tasks specified using formal languages such as temporal logic. The environments include legged robots, built on top of `dFlex` for physics-based differentiable simulation. The ∂gym framework leverages the `CSRL` toolkit to synthesize automata from linear temporal logic (LTL) task specifications, generating differentiable reward functions that can be seamlessly integrated with reinforcement learning algorithms from `DiffRL`, such as `SHAC` and `AHAC`.


## 🚀 Installation
Please check [INSTALL.md](./INSTALL.md) for installation details.

### Requirements

- [**Python**](https://www.python.org/) ≥ 3.10
- [**CUDA Toolkit**](https://developer.nvidia.com/cuda-12-4-1-download-archive) 12.4 — with a compatible Nvidia driver (e.g., version 550)
- [**CSRL**](https://github.com/alperkamil/csrl/) ≥ 2.0 — see the CSRL [installation guide](https://github.com/alperkamil/csrl/blob/master/INSTALL.md)
- [**dFlex & DiffRL**](https://github.com/imgeorgiev/DiffRL.git) ≥ commit bb59db5


### Basic Installation
```bash
git clone https://github.com/alperkamil/dgym
cd dgym
pip install -r requirements.txt
```

## 🧪 Running Experiments

Modify [`cfg/config.yaml`](./cfg/config.yaml) to configure logging with [Weights & Biases](https://wandb.ai/).

Then run an experiment:
```bash
python train.py alg=shac env=cheetah general.seed=0 general.device=cuda:0 wandb.project=project 'general.ltl="F\"tip_velocity_x>0.5\""'
```


## 📖 Citation

If this repository supports your research, we'd appreciate it if you could cite our paper:
```bibtex
@article{bozkurt2025dgym,
  title     = {Accelerated Learning with Linear Temporal Logic using Differentiable Simulation}, 
  author    = {Alper Kamil Bozkurt and Calin Belta and Ming C. Lin},
  year      = {2025},
  eprint    = {2506.01167},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url       = {https://arxiv.org/abs/2506.01167}
}
```
You can find the paper on [arXiv](https://arxiv.org/abs/2506.01167).


## 🛠️ Troubleshooting
If you run into any problems, please feel free to open an issue and include as many details as possible.
