import matplotlib.pyplot as plt
import os

def plot_f1_by_horizon(results: dict, title: str) -> None:
    horizons = sorted(results.keys())
    class_names = {0: "Down", 1: "Stationary", 2: "Up"}
    
    plt.figure(figsize=(8, 5))
    for class_label in [0, 1, 2]:
        f1_scores = [results[k][class_label] for k in horizons]
        plt.plot(horizons, f1_scores, marker='o', label=class_names[class_label])
    
    plt.title(title)
    plt.xlabel("Prediction Horizon (k)")
    plt.ylabel("F1 Score")
    plt.xticks(horizons)
    plt.legend()
    plt.grid()
    plt.tight_layout()
    os.makedirs("results/plots", exist_ok=True)
    plt.savefig(f"results/plots/{title.replace(' ', '_')}.png", dpi=150, bbox_inches='tight')
    plt.show()