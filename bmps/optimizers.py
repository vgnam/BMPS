"""LLM-based policy search: ProPS, ProPS+ and BMPS.

The three methods share the same loop and differ in what the LLM is shown:

- ``ProPS``: the history of evaluated parameters and their returns.
- ``ProPSPlus``: the history and a description of the environment.
- ``BMPS``: additionally a behavioral landscape, i.e. rollouts of the current,
  best and worst policies and of their neighbors, described by a VLM.
"""

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from jinja2 import Environment, PackageLoader

from bmps.policies import PARAM_HIGH, PARAM_LOW

PROMPTS = Environment(loader=PackageLoader("bmps", "prompts"))
PARAMETER_PATTERN = re.compile(r"params\[(\d+)\]:\s*([+-]?\d+(?:\.\d+)?)")


@dataclass
class Evaluation:
    """An evaluated policy in the optimization history."""

    parameters: np.ndarray
    mean_return: float
    trajectory: str = ""  # Only shown by ProPS+ with tabular policies.


@dataclass
class Rollout:
    """One rollout. ``frames`` is empty unless the rollout was rendered."""

    episode_return: float
    terminated_early: bool = False
    steps: list = field(default_factory=list)
    frames: list = field(default_factory=list)


@dataclass
class Sample:
    """An anchor or a neighbor in the behavioral landscape."""

    parameters: str
    rollout: Rollout
    behavior: str = None


def format_parameters(values, separator=", "):
    return separator.join(f"params[{i}]: {v:.5g}" for i, v in enumerate(values))


def parse_parameters(reply, expected):
    """Read ``params[i]: value`` pairs from the first line of an LLM reply."""
    first_line = reply.split("\n")[0]
    values = [float(value) for _, value in PARAMETER_PATTERN.findall(first_line)]
    if len(values) != expected:
        raise ValueError(f"Expected {expected} parameters, got {len(values)}")
    return np.array(values)


class ProPS:
    """Prompted Policy Search from numerical feedback only."""

    prompt_name = "props"

    def __init__(self, task, policy, llm, config, rng):
        self.task = task
        self.policy = policy
        self.llm = llm
        self.config = config
        self.rng = rng
        self.history = []
        self.iteration = 0
        self.env_steps = 0
        self.env_episodes = 0

    @property
    def tabular(self):
        return self.task.discrete_states

    @property
    def num_search_parameters(self):
        """Number of values that the LLM proposes."""
        return self.policy.num_parameters

    @property
    def best(self):
        return max(self.history, key=lambda evaluation: evaluation.mean_return)

    def warm_up(self):
        """Fill the history with random policies, one rollout each."""
        for _ in range(self.config["num_warmup_policies"]):
            self.policy.initialize()
            rollout = self.rollout()
            self._add_to_history(rollout.episode_return, rollout)

    def step(self, log_dir):
        """Run one iteration and return the mean return of the proposed policy."""
        prompt = self.build_prompt(log_dir)
        reply = self.llm.query(prompt)
        self.llm.record(reply)
        log = f"# Prompt\n\n{prompt}\n\n# Reply\n\n{reply.text}\n"
        Path(log_dir, "proposal.md").write_text(log, encoding="utf-8")

        proposal = parse_parameters(reply.text, self.num_search_parameters)
        self.apply_proposal(proposal)

        rollouts = [self.rollout() for _ in range(self.config["num_eval_rollouts"])]
        mean_return = float(np.mean([r.episode_return for r in rollouts]))
        self._add_to_history(mean_return, rollouts[0])
        self.iteration += 1
        return mean_return

    def apply_proposal(self, proposal):
        self.policy.set_parameters(proposal)

    def build_prompt(self, log_dir):
        name = self.prompt_name + ("_tabular" if self.tabular else "")
        return self.render_prompt(name)

    def render_prompt(self, name, **variables):
        config = self.config
        return PROMPTS.get_template(f"{name}.j2").render(
            env_description=f"env_descriptions/{config['env_description']}.j2",
            history=self.format_history(),
            iteration=self.iteration,
            num_params=self.num_search_parameters,
            actions=list(range(self.task.action_dim)) if self.tabular else None,
            target_return=config["target_return"],
            step_size=config["search_step_size"],
            **variables,
        )

    def format_history(self):
        return "".join(self.format_evaluation(entry) for entry in self.history)

    def format_evaluation(self, evaluation):
        parameters = format_parameters(self.history_parameters(evaluation), "; ")
        return f"{parameters}; f(params): {evaluation.mean_return:.2f}\n"

    def history_parameters(self, evaluation):
        return evaluation.parameters

    def rollout(self):
        """Run the current policy for one episode."""
        state = self.task.reset()
        episode_return = 0.0
        steps = []
        done = False
        while not done:
            action = self.policy.act(state)
            next_state, reward, done = self.task.step(action)
            steps.append((state, action, reward))
            episode_return += reward
            state = next_state
        self.env_steps += len(steps)
        self.env_episodes += 1
        return Rollout(episode_return, steps=steps)

    def _add_to_history(self, mean_return, rollout):
        evaluation = Evaluation(self.policy.get_parameters(), mean_return)
        if self.tabular:
            rows = "".join(f"{s} | {a} | {r}\n" for s, a, r in rollout.steps)
            evaluation.trajectory = f"State | Action | Reward\n{rows}"
        self.history.append(evaluation)


class ProPSPlus(ProPS):
    """ProPS with an environment description and, for tabular policies, trajectories."""

    prompt_name = "props_plus"

    def format_evaluation(self, evaluation):
        text = super().format_evaluation(evaluation)
        if self.tabular:
            text += f"Trajectory: {evaluation.trajectory}\n\n"
        return text


class BMPS(ProPS):
    """Behavior-guided Multimodal Policy Search.

    Without a VLM (``vlm=None``), the landscape keeps the same rollouts but shows
    only parameters and returns. This is the "w/o VLM descriptions" ablation.
    """

    def __init__(self, task, policy, llm, config, rng, vlm=None, subspace=None):
        super().__init__(task, policy, llm, config, rng)
        self.vlm = vlm
        self.subspace = subspace
        self._vlm_context = f"env_descriptions/{config['env_description']}.j2"
        if self.tabular:
            template = PROMPTS.get_template(self._vlm_context)
            self._vlm_context = template.render()

    @property
    def num_search_parameters(self):
        return (
            self.subspace.latent_dim if self.subspace else super().num_search_parameters
        )

    def step(self, log_dir):
        interval = self.config["latent_refresh_interval"]
        if self.subspace and self.iteration > 0 and self.iteration % interval == 0:
            self.subspace.refresh()
        return super().step(log_dir)

    def apply_proposal(self, proposal):
        if self.subspace:
            proposal = self.subspace.decode(self.policy.get_parameters(), proposal)
        super().apply_proposal(proposal)

    def history_parameters(self, evaluation):
        """In latent mode, project the history into the current subspace."""
        if not self.subspace:
            return evaluation.parameters
        latent = self.subspace.encode(
            self.policy.get_parameters(), evaluation.parameters
        )
        return np.round(np.clip(latent, PARAM_LOW, PARAM_HIGH), 1)

    def build_prompt(self, log_dir):
        landscape = self.explore_landscape()
        Path(log_dir, "landscape.md").write_text(landscape, encoding="utf-8")
        return self.render_prompt(
            "bmps",
            landscape=landscape,
            policy_type=self.config["policy"],
            latent=self.subspace is not None,
            full_dim=self.policy.num_parameters,
            latent_scale=self.config["latent_scale"],
        )

    # ------------------------------------------------------------------
    # Behavioral landscape
    # ------------------------------------------------------------------

    def explore_landscape(self):
        """Describe the neighborhoods of the current, best and worst policies."""
        current = self.policy.get_parameters()
        best = self.best
        worst = min(self.history, key=lambda evaluation: evaluation.mean_return)

        anchors = [("CURRENT", current), ("BEST (replay buffer)", best.parameters)]
        if worst.mean_return != best.mean_return:
            anchors.append(("WORST (replay buffer)", worst.parameters))

        blocks = ["## Neighborhood Behavioral Landscape\n"]
        try:
            for label, parameters in anchors:
                anchor, neighbors = self.explore_neighborhood(parameters)
                blocks.append(self.format_neighborhood(label, anchor, neighbors))
        finally:
            self.policy.set_parameters(current)
        return "\n\n".join(blocks)

    def explore_neighborhood(self, anchor):
        """Roll out an anchor and its neighbors, and describe them with the VLM."""
        candidates = [
            (anchor, np.zeros(self.num_search_parameters) if self.subspace else anchor)
        ]
        for _ in range(self.config["num_neighbors"]):
            candidates.append(self.perturb(anchor))

        samples = []
        for parameters, displayed in candidates:
            self.policy.set_parameters(parameters)
            samples.append(
                Sample(format_parameters(displayed), self.rendered_rollout())
            )

        if self.vlm:
            with ThreadPoolExecutor(self.config["vlm_max_workers"]) as executor:
                replies = list(executor.map(self.describe, samples))
            for sample, reply in zip(samples, replies):
                if reply is not None:
                    self.vlm.record(reply)
                    sample.behavior = reply.text.strip()

        neighbors = sorted(
            samples[1:], key=lambda s: s.rollout.episode_return, reverse=True
        )
        return samples[0], neighbors

    def perturb(self, anchor):
        """Sample a neighbor: ``anchor + step * sign * Poisson(rate)`` per coordinate.

        Returns the policy parameters and the vector shown to the LLM, which
        differ only in latent mode.
        """
        dim = self.num_search_parameters
        magnitude = self.rng.poisson(self.config["poisson_rate"], size=dim)
        sign = self.rng.choice([-1, 1], size=dim)
        delta = magnitude * sign * self.config["neighbor_step"]
        if self.subspace:
            latent = np.round(np.clip(delta, PARAM_LOW, PARAM_HIGH), 1)
            return self.subspace.decode(anchor, latent), latent
        neighbor = np.round(np.clip(anchor + delta, PARAM_LOW, PARAM_HIGH), 1)
        return neighbor, neighbor

    def rendered_rollout(self):
        """Run the current policy for exactly ``horizon`` steps and keep frames.

        An episode that ends early is restarted, so that the VLM always sees a
        full-length rollout. The return is that of the first episode.
        """
        horizon = self.task.horizon
        period = self.config["frame_sample_period"]
        state = self.task.reset()
        episode = 1
        episode_return = 0.0
        first_episode = None
        frames = []

        for t in range(horizon):
            sampled = self.vlm and (t % period == 0 or t == horizon - 1)
            # Tabular tasks are rendered before the action, others after it.
            image = self.task.render() if sampled and self.tabular else None
            action = self.policy.act(state)
            next_state, reward, done = self.task.step(action)
            if sampled and not self.tabular:
                image = self.task.render()
            episode_return += reward

            if sampled:
                kind = "first" if t == 0 else "last" if t == horizon - 1 else "periodic"
                frames.append(
                    {
                        "image": image,
                        "episode": episode,
                        "timestep": t,
                        "type": kind,
                        "reward": reward,
                        "state": np.array2string(np.asarray(state), precision=2),
                        "action": np.array2string(np.asarray(action), precision=2),
                    }
                )

            state = next_state
            if done:
                if first_episode is None:
                    first_episode = Rollout(episode_return, t + 1 < horizon)
                if t < horizon - 1:
                    state = self.task.reset()
                    episode += 1

        self.env_steps += horizon
        self.env_episodes += episode
        rollout = first_episode or Rollout(episode_return)
        rollout.frames = frames
        return rollout

    def describe(self, sample):
        """Ask the VLM to describe a rollout. Returns None if the VLM is unavailable."""
        rollout = sample.rollout
        prompt = PROMPTS.get_template("vlm.j2").render(
            env_description=self._vlm_context,
            episode_return=rollout.episode_return,
            terminated_early=rollout.terminated_early,
            parameters=sample.parameters,
            frames=rollout.frames,
        )
        try:
            return self.vlm.query(prompt, [frame["image"] for frame in rollout.frames])
        except RuntimeError:
            return None

    def format_sample(self, title, sample, indent):
        lines = [
            f"{title}  reward={sample.rollout.episode_return:.2f}",
            f"{indent}Params : {sample.parameters}",
        ]
        if self.vlm:
            behavior = sample.behavior or "(no VLM analysis available)"
            lines.append(f"{indent}Behavior: {behavior}")
        return lines

    def format_neighborhood(self, label, anchor, neighbors):
        lines = self.format_sample(f"### Anchor [{label}]", anchor, "  ")

        groups = [("Neighbors", "", neighbors)]
        if self.tabular:
            # Tabular prompts are long: show only the most informative contrast.
            groups = [("Top-2 highest-reward neighbors", " (highest)", neighbors[:2])]
            if len(neighbors) > 2:
                groups.append(
                    ("Bottom-2 lowest-reward neighbors", " (lowest)", neighbors[-2:])
                )

        for title, suffix, group in groups if neighbors else []:
            lines.append(f"\n  ---- {title} of [{label}] ----")
            for rank, neighbor in enumerate(group, start=1):
                heading = f"  Neighbor #{rank}{suffix}"
                lines.extend(self.format_sample(heading, neighbor, "    "))
        return "\n".join(lines)
