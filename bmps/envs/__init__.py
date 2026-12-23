"""Gymnasium environments used in the paper, behind one small interface."""

import gymnasium as gym
import numpy as np

from bmps.envs import pong  # noqa: F401  (registers Pong-v0)

MAZE_ID = "maze-sample-3x3-v0"


class Task:
    """A Gymnasium environment with a rollout horizon.

    Discrete observations are returned as integers and vector observations as
    float arrays.
    """

    def __init__(self, env_id, horizon, env_kwargs=None, render=False, seed=None):
        self.env_id = env_id
        self.horizon = horizon
        self.seed = seed
        render_mode = "rgb_array" if render else None
        if env_id == MAZE_ID:
            import gym_maze  # noqa: F401  (registers the maze environments)

            self.env = gym.make(env_id, enable_render=render_mode or False)
        else:
            self.env = gym.make(env_id, render_mode=render_mode, **(env_kwargs or {}))

        action_space = self.env.action_space
        self.discrete_actions = isinstance(action_space, gym.spaces.Discrete)
        self.action_dim = int(
            action_space.n if self.discrete_actions else action_space.shape[0]
        )

        state_space = self.env.observation_space
        self.discrete_states = env_id == MAZE_ID or isinstance(
            state_space, gym.spaces.Discrete
        )
        if env_id == MAZE_ID:
            self.state_dim = 9
        elif self.discrete_states:
            self.state_dim = int(state_space.n)
        else:
            self.state_dim = state_space.shape[0]

    def reset(self):
        # Only the first reset is seeded: later ones continue the random stream.
        observation, _ = self.env.reset(seed=self.seed)
        self.seed = None
        self.episode_steps = 0
        return self._state(observation)

    def step(self, action):
        observation, reward, terminated, truncated, _ = self.env.step(action)
        self.episode_steps += 1
        done = terminated or truncated or self.episode_steps >= self.horizon
        return self._state(observation), reward, done

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()

    def _state(self, observation):
        if self.env_id == MAZE_ID:
            column, row = observation
            return int(row * 3 + column)
        if self.discrete_states:
            return int(observation)
        return np.asarray(observation, dtype=float)
