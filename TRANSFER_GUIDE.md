# Transfer & Retraining Guide (Fixed Version)

To achieve the >90% evasion accuracy on your other system, follow these steps to transfer the "Correct" folder and start fresh.

### 1. Which folder to copy?
Copy the entire root directory: `c:\Users\shrasti patel\Downloads\BVRGym-main10feb\BVRGym-main`

### 2. Important: What about old models?
> [!WARNING]
> The checkpoints in the `trained/` folder were trained with **buggy physics**. 
> - **Recommendation**: Delete the contents of `trained/` and `runs/` on the new system to start a clean "Expert" run with fixed physics.
> - **Why?**: Resuming from a buggy model might cause the agent to stay "confused." Starting fresh ensures it learns the correct G-limits and missile avoidance from Step 0.

### 3. Setup on New System
Ensure you have the dependencies installed:
```powershell
pip install jsbsim stable-baselines3 gymnasium pandas matplotlib pymap3d
```

### 4. Verifying the "Fixed" state
Before starting the big 10M run, verify these 3 files have the fixes:
1.  **`jsb_gym/simObjects/missiles.py`**: Must use `get_true_airspeed()` for launch.
2.  **`jsb_gym/envs/BaseEnv.py`**: Must reset `tacview_logger` and `action_delay_buffer` in `reset()`.
3.  **`jsb_gym/simObjects/FDMObject.py`**: Must have corrected `get_gload()` (dividing by 32.17 or using `n-z-cg`).

### 5. Start the Training
Run this command on your other system:
```powershell
python main.py
```

### 6. Monitoring
Run TensorBoard to see the "Survival Time" and "Reward" curves go up:
```powershell
tensorboard --logdir runs
```

### 7. How to Visualize in Tacview (Saves automatically)
Training automatically saves checkpoints every 100,000 steps in `trained/`. To see how your model is performing at any time:

1. **Stop Training**: Press `Ctrl + C` in the training terminal.
2. **Update Evaluation Script**: Open `evaluate_checkpoint.py` and change `MODEL_PATH` to point to your latest zip file in `trained/`.
3. **Run Evaluation**:
   ```powershell
   python evaluate_checkpoint.py
   ```
4. **Merge for Tacview**:
   ```powershell
   python merge_tacview_csv.py
   ```
5. **Open in Tacview**: Go to `data_output/tacview/` and open `merged_flight.acmi`.
