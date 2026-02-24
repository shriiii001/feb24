import pandas as pd
import matplotlib.pyplot as plt
import os
import glob

def plot_performance(tacview_dir="data_output/tacview"):
    """
    Parses CSV logs from TacviewLogger and generates performance plots.
    """
    csv_files = glob.glob(os.path.join(tacview_dir, "*.csv"))
    if not csv_files:
        print(f"No CSV files found in {tacview_dir}")
        return

    plt.figure(figsize=(15, 10))
    
    # Plot 1: Altitude vs Time
    plt.subplot(2, 2, 1)
    for f in csv_files:
        if "RL" in f or "Blue" in f:
            df = pd.read_csv(f)
            if "Altitude" in df.columns:
                plt.plot(df["Time"], df["Altitude"], label="Agent Altitude")
    plt.title("Altitude vs Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Altitude (m)")
    plt.legend()
    plt.grid(True)

    # Plot 2: Miss Distance/Geometry (Conceptual)
    # This would normally calculate distance between agents from logs
    plt.subplot(2, 2, 2)
    plt.text(0.5, 0.5, "Miss Distance & Evasion Geometry\n(Tacview Playback Recommended)", 
             ha='center', va='center', fontsize=12)
    plt.title("Evasion Metrics")
    plt.grid(False)

    # Plot 3: Mach vs Time
    plt.subplot(2, 2, 3)
    # Mach calculation from tasks: Mach is not in TacviewLogger by default. 
    # For now, placeholder or calculate from coords if needed.
    plt.text(0.5, 0.5, "Energy Management (Mach/Ps)\n(Needs additional logging)", 
             ha='center', va='center', fontsize=12)
    plt.title("Energy vs Time")
    plt.grid(True)

    # Plot 4: G-Load (Conceptual)
    plt.subplot(2, 2, 4)
    plt.text(0.5, 0.5, "G-Load Trends\n(Sustained < 9G Target)", 
             ha='center', va='center', fontsize=12)
    plt.title("Control Stability")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("data_output/performance_analysis.png")
    print("Performance plots saved to data_output/performance_analysis.png")

if __name__ == "__main__":
    plot_performance()
