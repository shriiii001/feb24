import gymnasium as gym
from gymnasium import spaces

import numpy as np

from jsb_gym.agents.config import blue_agent, red_agent
from jsb_gym.agents.agents import RLBVRAgent, BTBVRAgent

from jsb_gym.utils.geospatial import dinstance_between_agents, bearing_between_agents, to_360, dinstance_between_simObj_agent, relative_bearing_between_agents
from jsb_gym.utils.loggers import TacviewLogger

from jsb_gym.utils.scale import scale_between_inv, scale_between

from jsb_gym.bts.bts import BVRBT
import copy
import random

class BVRBase(gym.Env):
    def __init__(self, conf):
        # Environment config file 
        super().__init__()
        self.conf = conf
        self.obs_shape = conf.observation_shape
        self.act_shape = conf.action_shape

        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=self.obs_shape, dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=self.act_shape, dtype=np.float32)        

        self.state = None
        self.done = False
        self.tacview_logger = None
        self.observation = {}

        # Stochastic Realism: Action Delay Buffer
        self.action_delay_buffer = []
        self.action_delay_steps = 2 # ~2 seconds delay with step_length=1

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Initialize agents with default configs
        self.blue_agent = RLBVRAgent(blue_agent, self)
        self.red_agent = BTBVRAgent(red_agent, self)

        # Clone the dataclass parameters to avoid shared state across environments
        self.blue_agent.agent_parameters = copy.deepcopy(blue_agent.agent_parameters)
        self.red_agent.agent_parameters = copy.deepcopy(red_agent.agent_parameters)

        # Enhanced Domain Randomization: Blue Agent
        self.blue_agent.agent_parameters.alt = random.uniform(3000, 12000)
        self.blue_agent.agent_parameters.vel = random.uniform(200, 350) # m/s (~0.6 to 1.1 Mach)
        self.blue_agent.agent_parameters.heading = random.uniform(0, 360)
        self.blue_agent.agent_parameters.lat += random.uniform(-0.1, 0.1)
        self.blue_agent.agent_parameters.long += random.uniform(-0.1, 0.1)

        # Enhanced Domain Randomization: Red Agent (Opponent)
        self.red_agent.agent_parameters.alt = random.uniform(3000, 12000)
        self.red_agent.agent_parameters.vel = random.uniform(200, 350)
        
        # Point toward blue agent roughly
        # Use a rough bearing since we don't have the updated bearing yet
        self.red_agent.agent_parameters.heading = random.uniform(0, 360)
        
        # Randomize start distance (40km to 100km)
        dist = random.uniform(40e3, 100e3)
        angle = random.uniform(0, 2*np.pi)
        # rough approx: 1 deg ~ 111km
        self.red_agent.agent_parameters.lat = self.blue_agent.agent_parameters.lat + (dist * np.cos(angle) / 111000.0)
        self.red_agent.agent_parameters.long = self.blue_agent.agent_parameters.long + (dist * np.sin(angle) / (111000.0 * np.cos(np.radians(self.blue_agent.agent_parameters.lat))))

        # Re-reset the agents to apply randomized parameters
        self.blue_agent.reset_agent()
        self.red_agent.reset_agent()

        self.red_agent.load_BT(BVRBT)
        
        self.all_agents = [self.blue_agent, self.red_agent]

        self.blue_agent.set_target(self.red_agent)
        self.red_agent.set_target(self.blue_agent)
        
        # Reset Logger and Buffers for clean episodes
        self.tacview_logger = None
        self.action_delay_buffer = []
        
        self.update_state()

        return self.state, {}

    def log_tacview(self):

        if self.conf.tacview_output_dir is not None:
            if self.tacview_logger is None:
                self.tacview_logger = TacviewLogger(self)
            elif self.done:
                self.tacview_logger.save_logs()
            else:
                self.tacview_logger.log_flight_data()
              
    def update_state(self):
        self.update_observation()
        obs_nn = self.from_obs2nn(self.blue_agent)
        
        if self.state is None:
            self.state = np.tile(obs_nn, (self.obs_shape[0], 1))
        else:
            self.state = np.roll(self.state, shift=-1, axis=0)
            self.state[-1,:] = obs_nn

    def update_observation(self):
        
        self.observation['bearing'] = to_360(bearing_between_agents(self.blue_agent, self.blue_agent.target))
        self.observation['heading'] = self.blue_agent.simObj.get_psi()
        self.observation['mach'] = self.blue_agent.simObj.get_mach()
        self.observation['altitude'] = self.blue_agent.simObj.get_altitude()
        self.observation['gload'] = self.blue_agent.simObj.get_gload()
        self.observation['ps'] = self.blue_agent.simObj.get_specific_excess_power()

        self.observation['d'] = dinstance_between_agents(self.blue_agent, self.blue_agent.target)

        # Closure rate (R-dot) calculation
        if 'd_prev' in self.observation:
            self.observation['rdot'] = (self.observation['d'] - self.observation['d_prev']) / self.conf.step_length
        else:
            self.observation['rdot'] = 0.0
        self.observation['d_prev'] = self.observation['d']

        self.observation['enemy_bearing'] = to_360(bearing_between_agents(self.red_agent, self.red_agent.target)) 
        self.observation['enemy_heading'] = self.red_agent.simObj.get_psi()
        self.observation['enemy_mach'] = self.red_agent.simObj.get_mach()
        self.observation['enemy_altitude'] = self.red_agent.simObj.get_altitude()

        self.observation['own_missile_active'] = 1.0 if self.blue_agent.is_own_missile_active() else 0.0
        self.observation['enemy_missile_active'] = 1.0 if self.red_agent.is_own_missile_active() else 0.0
        
        # Tracking relative geometry for rewards
        rel_bearing = relative_bearing_between_agents(self.blue_agent, self.red_agent)
        self.observation['rel_bearing'] = rel_bearing
        

    def step(self, action):
        # Stochastic Realism: Apply Action Delay
        self.action_delay_buffer.append(copy.deepcopy(action))
        if len(self.action_delay_buffer) > self.action_delay_steps:
            delayed_action = self.action_delay_buffer.pop(0)
        else:
            delayed_action = np.zeros_like(action) # Initial delay period

        # apply action to agent
        agent_action = self.from_nn2agent(delayed_action, self.blue_agent)
        
        for i in range(self.conf.step_length):
            self.blue_agent.apply_action(agent_action)
            self.red_agent.apply_action()
            
            self.update_state()
            self.done = self.is_done()
            self.reward = self.get_reward(self.done)
            if self.done:
                break
        return self.state, self.reward, self.done, self.max_episode_time_passed(), {'done': self.done, 'trunk': self.max_episode_time_passed()}

    def get_red_agent_actions(self):
        pass

    def from_obs2nn(self, agent):
        
        bearing_sin = np.sin(np.radians(self.observation['bearing']))
        bearing_cos = np.cos(np.radians(self.observation['bearing']))
        heading_sin = np.sin(np.radians(self.observation['heading']))
        heading_cos = np.cos(np.radians(self.observation['heading']))
        
        mach = scale_between(self.observation['mach'], a_min = 0.1, a_max = 2.0)
        altitude = scale_between(self.observation['altitude'], a_min = 0, a_max = 20000)
        d = scale_between(self.observation['d'], a_min = 0.0, a_max = 150e3)
        rdot = scale_between(self.observation['rdot'], a_min = -1000.0, a_max = 1000.0)
        gload = scale_between(self.observation['gload'], a_min = -3.0, a_max = 9.0)
        
        enemy_mach = scale_between(self.observation['enemy_mach'], a_min = 0.1, a_max = 2.0)
        enemy_altitude = scale_between(self.observation['enemy_altitude'], a_min = 0, a_max = 20000)
        
        obs_nn = np.array([
            bearing_sin, bearing_cos, 
            heading_sin, heading_cos, 
            mach, altitude, d, rdot, gload,
            enemy_mach, enemy_altitude, 
            self.observation['own_missile_active'], 
            self.observation['enemy_missile_active'],
            np.sin(np.radians(self.observation['rel_bearing'])),
            np.cos(np.radians(self.observation['rel_bearing']))
        ])
        
        # Sensor Noise: Partial Observability / Noise
        noise = np.random.normal(0, 0.02, size=obs_nn.shape)
        obs_nn = obs_nn + noise
        obs_nn = np.clip(obs_nn, -1.0, 1.0)

        return obs_nn
        
        
        

    
    def from_nn2agent(self, action, agent):
        # heading 
        action[0] = scale_between_inv(action[0],
                                      a_min= agent.simObj.conf.aircraft_limits.psi_min,
                                        a_max= agent.simObj.conf.aircraft_limits.psi_max)        
        # altitude 
        action[1] = scale_between_inv(action[1],
                                      a_min= agent.simObj.conf.aircraft_limits.alt_min,
                                        a_max= agent.simObj.conf.aircraft_limits.alt_max)
        # throttle: 0.0 - 1.0 (continuous control for energy management)
        action[2] = scale_between_inv(action[2], a_min=0.0, a_max=1.0)
        return action


    def get_reward(self, is_done):
        reward = 0.1  # Survival incentive

        if is_done:
            if self.red_agent.healthPoints <= 0.0:
                reward += 20.0  # Mission success
            if self.blue_agent.healthPoints <= 0.0:
                reward -= 20.0  # Mission failure
            return reward

        # Tactical Rewards: Notching & Cranking
        for i in self.red_agent.ammo:
            missile = self.red_agent.ammo[i]
            if missile.is_active() and missile.target == self.blue_agent:
                dist = dinstance_between_simObj_agent(missile, self.blue_agent)
                
                if dist < 40000: # Within 40km (threat zone)
                    # Penalty for closure rate
                    if self.observation['rdot'] < 0:
                        reward -= abs(self.observation['rdot']) / 1000.0 * 0.1
                    
                    # Aspect angle based "Notch" reward (roughly 90 deg rel_bearing to missile)
                    # rel_bearing is to the red agent, not necessarily the missile, 
                    # but missile usually comes from red agent's direction initially.
                    if 70 < abs(self.observation['rel_bearing']) < 110:
                        reward += 0.2 # Reward tactical positioning (Notch)
                
                if missile.target_lost:
                    reward += 5.0 # High reward for successful spoofing

        # Energy Realism Penalties
        gload = self.observation['gload']
        if abs(gload) > 7.0:
            reward -= 0.05 * (abs(gload) - 7.0) # Penalize high-G spam
        
        if self.observation['ps'] < -50: # Losing energy fast
            reward -= 0.02
        
        mach = self.observation['mach']
        if mach < 0.6:
            reward -= 0.1 # Vulnerable speed penalty
            
        return reward

    def is_done(self):
        for agent in self.all_agents:
            if agent.healthPoints <= 0.0:
                return True
            
        
        if self.max_episode_time_passed():
            return True 
        return False
    
    def max_episode_time_passed(self):
        if self.blue_agent.simObj.get_sim_time_sec() >= self.conf.max_episode_time:
            return True 
        return False
               

