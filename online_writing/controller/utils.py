from pathlib import Path

import matplotlib.pyplot as plt
from loguru import logger


def plt_and_save_curves(dim, curves):
    plt.figure(figsize=(8, 5))
    for y in curves:
        plt.plot(y, alpha=0.25)

    plt.title(f"Generated {dim} Curves")
    plt.xlabel("Time label")
    plt.ylabel(f"{dim} Value")

    controller_dir = Path(__file__).parent
    generation_results_dir = controller_dir / "generation"
    generation_results_dir.mkdir(exist_ok=True)
    save_path = generation_results_dir / f"{dim}_simulation_results.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved curve plot: {}", save_path.resolve())


def get_total_scenes_count():
    return 60
