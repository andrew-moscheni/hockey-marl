"""
    This script defines the environment and the physical interactions within it.

    The environment will be modelled using OpenAI's PettingZoo environment, which is built for
    MARL tasks. Specifically, we will use the ParallelEnv since it works better for simultaneous agent
    movement. We will also use pymunk as our physics engine to simulate puck and player dynamics on ice.
"""

# import dependencies
import functools # used to cache space definitions
import numpy as np
import pymunk # 2D rigid body physics simulation
from gymnasium import spaces # allows for continuous control
from pettingzoo import ParallelEnv

class HockeyMARLEnv(ParallelEnv):
    metadata = {"render_modes": ["human"], "name": "hockey_marl_v0"}

    def __init__(self, render_mode=None):
        self.render_mode = None
        self.possible_agents = [f"home_{i}" for i in range(6)] + [f"away_{j}" for j in range(6)]
        self.rink_length = 200.0
        self.rink_width = 85.0
        self.max_steps = 3600

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        # Self + Puck + Nets + 11 other players = 55 dims
        return spaces.Box(low=-np.inf, high=np.inf, shape=(55,), dtype=np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        # thrust in both directions, stick_angle, and shoot_trigger
        return spaces.Box(low=-1.0, high=1.0, shape=(4,0), dtype=np.float32)

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]
        self.step_count = 0
        self._init_physics()

        observations = {agent: self._get_obs(agent) for agent in self.agents}
        infos = {agent: {} for agent in self.agents}
        return observations, infos

    def _init_physics(self):
        self.space = pymunk.Space()
        self.space.dampling = 0.96 # Simulates ice glide

        # rink walls
        static_body = self.space.static_body
        L, W, R = self.rink_length, self.rink_width, 28.0
        walls = [
            pymunk.Segment(static_body, (R, 0), (L-R, 0), 1.0),
            pymunk.Segment(static_body, (R, W), (L - R, W), 1.0),
            pymunk.Segment(static_body, (0, R), (0, W-R), 1.0),
            pymunk.Segment(static_body, (L, R), (L, W - R), 1.0)
        ]

        # rounded corners
        corners = [
            ((R, R), np.pi, 1.5 * np.pi),
            ((L - R, R), 1.5 * np.pi, 2.0 * np.pi),
            ((L - R, W - R), 0.0, 0.5 * np.pi),
            ((R, W - R), 0.5 * np.pi, np.pi)
        ]
        num_arc_segs = 10
        for (cx, cy), start_angle, end_angle in corners:
            angles = np.linspace(start_angle, end_angle, num_arc_segs+1)
            for i in range(num_arc_segs):
                p1 = (cx + R * np.cos(angles[i]), cy + R * np.sin(angles[i]))
                p2 = (cx + R * np.cos(angles[i +1]), cy + R * np.sin(angles[i + 1]))
                walls.append(pymunk.Segment(static_body, p1, p2, 1.0))

        for w in walls:
            w.elasticity = 0.7
            w.friction = 0.1
            self.space.add(w)

        # physical goal nets
        net_depth = 3.33
        left_net_x = 11.0
        right_net_x = 189.0
        left_post_y = 39.5
        right_post_y = 45.5
        net_segments = [
            # Left Net
            pymunk.Segment(static_body, (left_net_x, left_post_y), (left_net_x - net_depth, left_post_y), 0.3),
            pymunk.Segment(static_body, (left_net_x, right_post_y), (left_net_x - net_depth, right_post_y), 0.3),
            pymunk.Segment(static_body, (left_net_x - net_depth, left_post_y), (left_net_x - net_depth, right_post_y), 0.3),
            # Right Net
            pymunk.Segment(static_body, (right_net_x, left_post_y), (right_net_x + net_depth, left_post_y), 0.3),
            pymunk.Segment(static_body, (right_net_x, right_post_y), (right_net_x + net_depth, right_post_y), 0.3),
            pymunk.Segment(static_body, (right_net_x + net_depth, left_post_y), (right_net_x + net_depth, right_post_y), 0.3)
        ]
        for ns in net_segments:
            ns.elasticity = 0.2
            ns.friction = 0.5
            self.space.add(ns)

        # Puck spawn at center ice
        puck_moment = pymunk.moment_for_circle(0.17, 0, 0.5)
        self.puck_body = pymunk.Body(0.17, puck_moment)
        self.puck_body.position = (self.rink_length / 2, self.rink_width / 2)
        puck_shape = pymunk.Circle(self.puck_body, 0.5)
        puck_shape.elasticity = 0.8
        self.space.add(self.puck_body, puck_shape)

        # Spawn players
        self.player_bodies = {}
        for agent in self.agents:
            moment = pymunk.moment_for_circle(85.0, 0, 1.5)
            body = pymunk.Body(85.0, moment)

            # Set initial faceoff formations
            body.position = (50.0, 42.5) if "home" in agent else (150.0, 42.5)
            shape = pymunk.Circle(body, 1.5)
            shape.elasticity = 0.4
            self.space.add(body, shape)
            self.player_bodies[agent] = body

    def step(self, actions):
        self.step_count += 1

        # Apply Forces from agent actions
        for agent, action in actions.items():
            body = self.player_bodies[agent]
            force_x = float(action[0]) * 500.0 # take scaled normalized thrust and gives it a value
            force_y = float(action[1]) * 500.0
            body.apply_force_at_local_point((force_x,force_y), (0, 0))

            # Handle shooting/passing if close to puck
            if action[3] > 0.5:
                dist = np.linalg.norm(np.array(body.position) - np.array(self.puck_body.position))
                if dist < 3.5:
                    shot_dir = np.array([np.cos(action[2] * np.pi), np.sin(action[2] * np.pi)])
                    self.puck_body.apply_impulse_at_local_point(tuple(shot_dir * 40.0), (0, 0))

        # Step Physics Engine (60Hz)
        self.space.step(1.0 / 60.0)

        # Calculate Rewards & Check Termination
        rewards, goal_scored = self._compute_rewards()
        terminations = {agent: goal_scored for agent in self.agents}
        truncations = {agent: self.step_count >= self.max_steps for agent in self.agents}
        observations = {agent: self._get_obs(agent) for agent in self.agents}
        infos = {agent: {} for agent in self.agents}

        if goal_scored or self.step_count >= self.max_steps:
            self.agents = [] # empty on done

        return observations, rewards, terminations, truncations, infos

    def _get_obs(self, agent):
        body = self.player_bodies[agent]
        ax, ay = body.position
        avx, avy = body.velocity
        is_home = "home" in agent

        # self state (3 dims) [velocity_x, velocity_y, stamina placeholder]
        self_obs = [avx, avy, 1.0]

        # puck state (4 dims)
        px, py = self.puck_body.position
        pvx, pvy = self.puck_body.velocity
        puck_obs = [px - ax, py - ay, pvx - avx, pvy - avy]

        # net relative state (4 dims) [own net first, opponent net second]
        left_net = (11.0, 42.5)
        right_net = (189.0, 42.5)
        own_net, opp_net = (left_net, right_net) if is_home else (right_net, left_net)
        net_obs = [
            own_net[0] - ax, own_net[1] - ay,
            opp_net[0] - ax, opp_net[1] - ay
        ]

        # Other 11 players (44 dims): 5 teammates + 6 opponents, sorted by distance
        teammates = []
        opponents = []
        for other in self.possible_agents:
            if other == agent: continue

            ob = self.player_bodies[other]
            dx, dy = ob.position.x - ax, ob.position.y - ay
            dvx, dvy = ob.velocity.x - avx, ob.velocity.y - avy
            dist_sq = dx * dx + dy * dy
            entry = (dist_sq, [dx, dy, dvx, dvy])

            if ("home" in other) == is_home:
                teammates.append(entry)
            else:
                opponents.append(entry)

        teammates.sort(key=lambda x: x[0])
        opponents.sort(key=lambda x: x[0])

        players_obs = []
        for _, feat in teammates + opponents:
            players_obs.extend(feat)

        return np.array(self_obs + puck_obs + net_obs + players_obs, dtype=np.float32)

    def _compute_rewards(self):
        # check if puck crossed goal line
        px, py = self.puck_body.position
        rewards = {agent: 0.0 for agent in self.agents}
        goal_scored = False

        if 39.5 <= py <= 45.5:
            goal_scored = True
            if 7.67 <= px <= 11.0: # away scored
                for a in self.agents:
                    rewards[a] = 10.0 if "away" in a else -10.0
            elif 189.0 <= px <= 192.33: # home scored
                for a in self.agents:
                    rewards[a] = 10.0 if "home" in a else -10.0

        return rewards, goal_scored
