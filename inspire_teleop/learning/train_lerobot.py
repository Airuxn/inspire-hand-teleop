# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["lerobot[training]==0.7.0"]
# ///
"""Train a LeRobot policy on an exported dataset; arguments go to `lerobot-train`.

Shares its environment with `export_lerobot.py` (same dependency block), so `uv run` reuses
the one it built. `inspire-teleop train` and the app's Train step run it that way.
"""

# pyright: reportMissingImports=false
from lerobot.scripts.lerobot_train import main

if __name__ == "__main__":
    main()
