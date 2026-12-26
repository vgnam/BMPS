# BMPS: Behavior-Guided Multimodal Policy Search

[![Paper: PDF](https://img.shields.io/badge/Paper-PDF-b31b1b?labelColor=555555&logo=adobeacrobatreader&logoColor=white)](paper/BMPS.pdf)
![AAMAS: 2027](https://img.shields.io/badge/AAMAS-2027-7e57c2?labelColor=555555)
![Python: 3.10+](https://img.shields.io/badge/Python-3.10+-3776ab?labelColor=555555&logo=python&logoColor=white)
![Tasks: 13](https://img.shields.io/badge/Tasks-13-0f8a78?labelColor=555555)

Vu Gia Nam<sup>1</sup>, Nguyen Tran Minh Nhat<sup>1</sup>, Nguyen Viet Anh<sup>1</sup>, Pham Vu Tuan Dat<sup>1</sup>, Long Doan<sup>2</sup>, Loc Nguyen<sup>1</sup>, Huynh Thi Thanh Binh<sup>1,*</sup>

<sup>1</sup> Hanoi University of Science and Technology &nbsp; <sup>2</sup> George Mason University &nbsp; <sup>*</sup> Corresponding author

## News

- **2026**: *Behavior-Guided Multimodal Policy Search: Leveraging Vision-Language Models for Reinforcement Learning* has been accepted at **AAMAS 2027** (main proceedings). 🎉

## How it works

BMPS uses a large language model (LLM) as a black-box optimizer of policy parameters. Earlier LLM-based optimizers rely on returns and text, which show whether a policy fails but say little about why. BMPS adds a *behavioral landscape*: descriptions, written by a vision-language model (VLM), of how nearby policies actually behave.

Each iteration works as follows:

1. **Neighborhood sampling.** Take three anchor policies: the current, best and worst ones. Sample neighbors around each by moving each parameter a random number of small steps, drawn from a Poisson distribution (possibly zero), and run one rollout per neighbor.
2. **Visual analysis.** Sample frames from these rollouts, one every 50 environment steps. The VLM describes the behavior in each rollout, such as motion patterns and failure modes.
3. **Policy proposal.** The LLM reads the descriptions together with the history of parameters and returns, then proposes new policy parameters.
4. **Evaluation.** Run the proposed policy for 20 rollouts, add its mean return to the history, and update the anchors.

## Citation

```bibtex
@inproceedings{nam2027bmps,
  title     = {Behavior-Guided Multimodal Policy Search: Leveraging Vision-Language Models for Reinforcement Learning},
  author    = {{Vu Gia Nam} and {Nguyen Tran Minh Nhat} and {Nguyen Viet Anh} and {Pham Vu Tuan Dat} and {Long Doan} and {Loc Nguyen} and {Huynh Thi Thanh Binh}},
  booktitle = {Proceedings of the 26th International Conference on Autonomous Agents and Multiagent Systems (AAMAS)},
  year      = {2027}
}
```
