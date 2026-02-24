from jsb_gym.envs.BaseEnv import BVRBase
from jsb_gym.envs.config import baseEnv_conf

from stable_baselines3.common.env_util import make_vec_env
from torch.utils.tensorboard import SummaryWriter
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3 import PPO
import os
import glob


class GymCallback(BaseCallback):
    def __init__(self, save_freq=100000):
        super().__init__()
        self.writer = SummaryWriter("runs/BVR_Evasive_Expert")
        self.save_freq = save_freq

    def _on_step(self):
        if self.num_timesteps % self.save_freq == 0:
            self.model.save(f"trained/BVR_Evasive_Expert_PPO_{self.num_timesteps}")
            print(f"Saved model at {self.num_timesteps} steps.")

        infos = self.locals.get("infos", [])
        for info in infos:
            if info.get("done"):
                # Enhanced metrics
                self.writer.add_scalar("env/survival_time", info["trunk"], global_step=self.num_timesteps)
                self.writer.add_scalar("env/reward", self.locals.get("rewards")[0], global_step=self.num_timesteps)
        return True


def main():
    print("Starting EXPERT training for Evasive Maneuvering...")
    
    # Path to checkpoints
    checkpoint_dir = "trained"
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
        
    checkpoint_pattern = os.path.join(checkpoint_dir, "BVR_Evasive_Expert_PPO_*.zip")
    checkpoints = glob.glob(checkpoint_pattern)
    
    vec_env = make_vec_env(BVRBase, n_envs=4, vec_env_cls=SubprocVecEnv, env_kwargs={'conf': baseEnv_conf})        
    
    if checkpoints:
        latest_checkpoint = max(checkpoints, key=os.path.getctime)
        print(f"Resuming from checkpoint: {latest_checkpoint}")
        model = PPO.load(
            latest_checkpoint, 
            env=vec_env, 
            tensorboard_log="runs",
        )
    else:
        print("No checkpoint found. Starting EXPERT training from scratch.")
        # Optimizing hyperparameters for high-fidelity flight
        model = PPO(
            "MlpPolicy", 
            vec_env, 
            verbose=1, 
            tensorboard_log="runs",
            learning_rate=2e-4, # Slightly lower for stability
            n_steps=4096,       # Larger batch for complex dynamics
            batch_size=128,
            n_epochs=15,
            gamma=0.995,        # Focus on longer horizon
            gae_lambda=0.98,
            clip_range=0.2,
            ent_coef=0.02,      # Encourage exploration of maneuvers
        )
    
    total_timesteps = 10_000_000 # Increased for expert convergence
    model.learn(total_timesteps=total_timesteps, callback=GymCallback())

    model.save("trained/BVR_Evasive_Expert_Final")
    print("Expert Training complete. Model saved to trained/BVR_Evasive_Expert_Final")


if __name__ == "__main__":
    main()