"""
This module models a problem where a little panda tries to catch a butterfly in a GridWorld.
The GridWorld consists of a rectangular grid. At the start, both the butterfly and the panda 
are placed randomly on the grid. The butterfly moves slower than the panda, including diagonal moves, 
so the panda must catch the butterfly before it escapes.
"""

import random
import pygame
import sys
from os import path
import numpy as np
import gymnasium as gym
from enum import Enum


class AgentAction(Enum):
    RIGHT = 0
    UP = 1
    LEFT = 2
    DOWN = 3


class GridWorld:
    def __init__(self, grid_rows=4, grid_cols=5, fps=1):
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.fps = fps
        self.last_action = ""

        self.action_space = gym.spaces.Discrete(4)
        self._action_to_direction = {
            0: np.array([0, 1]),   # right
            1: np.array([-1, 0]),  # up
            2: np.array([0, -1]),  # left
            3: np.array([1, 0]),   # down
        }

        self.butterfly_move_counter = 0
        self.reset()
        self._init_pygame()

    def _init_pygame(self):
        pygame.init()
        self.clock = pygame.time.Clock()
        self.action_font = pygame.font.SysFont("Calibre", 30)
        self.action_info_height = self.action_font.get_height()

        self.cell_width = 64
        self.cell_height = 64
        self.cell_size = (self.cell_width, self.cell_height)

        self.window_size = (
            self.cell_width * self.grid_cols,
            self.cell_height * self.grid_rows + self.action_info_height,
        )

        self.window_surface = pygame.display.set_mode(self.window_size)

        # Load sprites
        base_path = path.dirname(__file__)
        self.agent_img = pygame.transform.scale(
            pygame.image.load(path.join(base_path, "sprites/panda_face.png")),
            self.cell_size,
        )
        self.floor_img = pygame.transform.scale(
            pygame.image.load(path.join(base_path, "sprites/floor.png")),
            self.cell_size,
        )
        self.goal_img = pygame.transform.scale(
            pygame.image.load(path.join(base_path, "sprites/butterfly.png")),
            self.cell_size,
        )

    def reset(self):
        self.agent_pos = [
            random.randint(0, self.grid_rows - 1),
            random.randint(0, self.grid_cols - 1),
        ]
        self.target_pos = self.agent_pos
        while self.target_pos == self.agent_pos:
            self.target_pos = [
                random.randint(0, self.grid_rows - 1),
                random.randint(0, self.grid_cols - 1),
            ]
        self.butterfly_move_counter = 0
        return self.agent_pos, self.target_pos

    def perform_action(self, action):
        self.last_action = AgentAction(action).name
        move = self._action_to_direction[action]

        new_row = self.agent_pos[0] + move[0]
        new_col = self.agent_pos[1] + move[1]

        if 0 <= new_row < self.grid_rows:
            self.agent_pos[0] = new_row
        if 0 <= new_col < self.grid_cols:
            self.agent_pos[1] = new_col

        self.butterfly_move_counter += 1
        if self.butterfly_move_counter >= 3:
            self._move_target_randomly()
            self.butterfly_move_counter = 0

        return self.agent_pos == self.target_pos

    def _move_target_randomly(self):
        possible_moves = [
            np.array([0, 1]),    # right
            np.array([-1, 0]),   # up
            np.array([0, -1]),   # left
            np.array([1, 0]),    # down
            np.array([-1, 1]),   # up-right
            np.array([-1, -1]),  # up-left
            np.array([1, 1]),    # down-right
            np.array([1, -1]),   # down-left
        ]
        random.shuffle(possible_moves)

        for move in possible_moves:
            new_row = self.target_pos[0] + move[0]
            new_col = self.target_pos[1] + move[1]

            if (
                0 <= new_row < self.grid_rows
                and 0 <= new_col < self.grid_cols
                and [new_row, new_col] != self.agent_pos
            ):
                self.target_pos = [new_row, new_col]
                return

    def render(self):
        self._process_events()
        self.window_surface.fill((255, 255, 255))

        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                pos = (c * self.cell_width, r * self.cell_height)
                self.window_surface.blit(self.floor_img, pos)

                if [r, c] == self.target_pos:
                    self.window_surface.blit(self.goal_img, pos)
                if [r, c] == self.agent_pos:
                    self.window_surface.blit(self.agent_img, pos)

        text_img = self.action_font.render(
            f"Action: {self.last_action}", True, (0, 0, 0), (255, 255, 255)
        )
        text_pos = (0, self.window_size[1] - self.action_info_height)
        self.window_surface.blit(text_img, text_pos)

        pygame.display.update()
        self.clock.tick(self.fps)

    def _process_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                pygame.quit()
                sys.exit()


if __name__ == "__main__":
    env = GridWorld()
    env.render()

    while True:
        rand_action = env.action_space.sample()
        print(f"Action chosen by agent: {rand_action}")

        caught = env.perform_action(rand_action)
        env.render()

        if caught:
            print("Caught the butterfly! *-*")
            pygame.quit()
            sys.exit()
