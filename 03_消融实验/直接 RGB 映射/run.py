from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ablation_common.pipeline import main

if __name__ == "__main__":
    main("direct_rgb", HERE)
