# Behavior-Guided Multimodal Policy Search

Official implementation of the AAMAS 2027 (main proceedings) paper:

> **Behavior-Guided Multimodal Policy Search: Leveraging Vision-Language Models for Reinforcement Learning**
>
> Vu Gia Nam<sup>1</sup>, Nguyen Tran Minh Nhat<sup>1</sup>, Nguyen Viet Anh<sup>1</sup>, Pham Vu Tuan Dat<sup>1</sup>, Long Doan<sup>2</sup>, Loc Nguyen<sup>1</sup>, Huynh Thi Thanh Binh<sup>1,*</sup>
>
> <sup>1</sup> Hanoi University of Science and Technology &nbsp; <sup>2</sup> George Mason University &nbsp; <sup>*</sup> Corresponding author

BMPS uses a large language model (LLM) as a black-box optimizer of policy
parameters. In every iteration it samples policies around the current, best and
worst policies, lets a vision-language model (VLM) describe how each of them
behaves from rendered frames, and gives these descriptions to the LLM together
with the history of parameters and returns.

[Technical report](https://drive.google.com/drive/folders/1wo-JWb6zx5pGAp9Xdd5sQJ8Iu1JiX60X)

## Methods

| `method` | What the LLM sees |
|---|---|
| `props` | ProPS: history of parameters and returns |
| `props_plus` | ProPS+: history and a description of the environment |
| `bmps` | BMPS: history and a behavioral landscape described by a VLM |

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/vgnam/BMPS.git
cd BMPS
pip install -r requirements.txt
pip install ./third_party/gym-maze ./third_party/gym-navigation
```

The models are called through [LiteLLM](https://docs.litellm.ai/docs/providers).
The default ones, GPT-OSS-120B and Gemma 3 27B-IT, are served by NVIDIA NIM. Put
your key in a `.env` file in this folder:

```
NVIDIA_NIM_API_KEY=...
```

On a machine without a display, set `SDL_VIDEODRIVER=dummy` for the Pygame
environments and `MUJOCO_GL=egl` for the MuJoCo ones.

## Usage

```bash
python main.py configs/swimmer.yaml                       # BMPS
python main.py configs/swimmer.yaml --method props_plus   # ProPS+
python main.py configs/swimmer.yaml --method props        # ProPS
```

`configs/default.yaml` lists and explains all settings. The other files set the
task, and any setting can be overridden on the command line:

```bash
python main.py configs/mountain_car.yaml --num-neighbors 3 --seed 1
python main.py configs/swimmer.yaml --llm-model openai/gpt-4o --vlm-model openai/gpt-4o
```

| Policy | Configs |
|---|---|
| Tabular | `frozen_lake`, `cliff_walking`, `maze` |
| Linear, discrete actions | `mountain_car`, `navigation`, `pong`, `acrobot`, `lunar_lander` |
| Linear, continuous actions | `mountain_car_continuous`, `inverted_pendulum`, `inverted_double_pendulum`, `reacher`, `swimmer`, `hopper`, `walker2d` |
| MLP in a random subspace (BMPS only) | `swimmer_mlp`, `hopper_mlp` |

The MLP configs use hidden layers `[8, 8]`; use `--hidden-sizes "[16, 16]"` for
the larger network.

Each run writes a folder in `logs/`:

| File | Content |
|---|---|
| `config.yaml` | Settings of the run, without API keys |
| `progress.csv` | Returns, environment steps, tokens and time per iteration |
| `best_policy.json` | Best parameters found so far |
| `history.json` | All evaluated policies |
| `iteration_*/` | Behavioral landscape, prompt and LLM reply |

## Ablation: BMPS without VLM descriptions

This variant keeps the neighborhood sampling and shows the neighbors' parameters
and returns to the LLM, but leaves out the VLM descriptions:

```bash
python main.py configs/swimmer.yaml --use-vlm false
```

| Method | Mountain Car | Swimmer |
|---|---|---|
| BMPS | **−112.01 ± 2.85** | **309.36 ± 51.83** |
| BMPS w/o VLM descriptions | −114.74 ± 5.37 | 241.75 ± 80.94 |

## Code structure

```
main.py            Command line
configs/           Default settings and one file per experiment
bmps/training.py   Experiment setup, main loop and logging
bmps/optimizers.py ProPS, ProPS+ and BMPS
bmps/policies.py   Tabular, linear and MLP policies, random subspace
bmps/models.py     LLM and VLM access
bmps/envs/         Environment wrapper and Pong
bmps/prompts/      Prompt templates and environment descriptions
third_party/       Maze and navigation environments
```

## Citation

```bibtex
@inproceedings{nam2027bmps,
  title     = {Behavior-Guided Multimodal Policy Search: Leveraging Vision-Language Models for Reinforcement Learning},
  author    = {{Vu Gia Nam} and {Nguyen Tran Minh Nhat} and {Nguyen Viet Anh} and {Pham Vu Tuan Dat} and {Long Doan} and {Loc Nguyen} and {Huynh Thi Thanh Binh}},
  booktitle = {Proceedings of the 26th International Conference on Autonomous Agents and Multiagent Systems (AAMAS)},
  year      = {2027}
}
```

## Contact

| Author | Email |
|---|---|
| Vu Gia Nam | nam.vg235982@sis.hust.edu.vn |
| Nguyen Tran Minh Nhat | nhat.ntm235986@sis.hust.edu.vn |
| Nguyen Viet Anh | anh.nv235894@sis.hust.edu.vn |
| Pham Vu Tuan Dat | dat.pvt251081m@sis.hust.edu.vn |
| Long Doan | ldoan5@gmu.edu |
| Loc Nguyen | loc.nm235765@sis.hust.edu.vn |
| Huynh Thi Thanh Binh (corresponding author) | binhht@soict.hust.edu.vn |

## License

This code is released under the [MIT License](LICENSE). The environments in
`third_party/` keep their own licenses: [gym-maze](https://github.com/tuzzer/gym-maze)
is MIT and [gym-navigation](https://github.com/NickGeramanis/gym-navigation) is
GPL-3.0. Both were modified for this project.
