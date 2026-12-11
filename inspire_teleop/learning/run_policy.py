# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["lerobot[training]==0.7.0"]
# ///
"""Run a trained LeRobot policy for the app's Run a policy step.

Shares its environment with `export_lerobot.py` (same dependency block). The app sends each
scene camera frame with the measured state on stdin and gets the next action back on stdout,
in the binary protocol of `inspire_teleop.policy`; everything LeRobot prints goes to stderr.

    uv run run_policy.py --model <run>/checkpoints/last/pretrained_model --action-steps 10

where <run> is a training run in ~/.local/share/inspire-hand-teleop/policies/.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import time

# pyright: reportMissingImports=false
import numpy as np

READY, STEP, RESET = b"R", b"S", b"N"
STEP_HEADER = struct.Struct("<HH12f")  # image height, width, state
REPLY = struct.Struct("<6ff")  # action, inference time in ms


def read_exact(stream, n: int) -> bytes:
    data = stream.read(n)
    if len(data) < n:
        raise EOFError
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a trained policy for the app.")
    parser.add_argument("--model", required=True, help="the pretrained_model folder")
    parser.add_argument(
        "--action-steps", type=int, default=10, help="actions run before the policy looks again"
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    replies = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)  # LeRobot's prints must not end up in the protocol
    sys.stdout = sys.stderr

    import torch
    from lerobot.common.control_utils import predict_action
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    config = PreTrainedConfig.from_pretrained(args.model)
    config.device = args.device
    if hasattr(config, "n_action_steps"):
        config.n_action_steps = max(1, min(args.action_steps, config.chunk_size))
    policy = get_policy_class(config.type).from_pretrained(args.model, config=config)
    policy.to(args.device)
    preprocessor, postprocessor = make_pre_post_processors(
        config,
        pretrained_path=args.model,
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )
    device = torch.device(args.device)
    image_shape = config.input_features["observation.images.scene"].shape  # (C, H, W)
    print(
        f"Loaded {config.type} from {args.model}; it looks again every "
        f"{getattr(config, 'n_action_steps', 1)} frames",
        file=sys.stderr,
        flush=True,
    )
    replies.write(READY)

    requests = sys.stdin.buffer
    while True:
        try:
            kind = read_exact(requests, 1)
        except EOFError:
            return 0
        if kind == RESET:
            policy.reset()
            continue
        if kind != STEP:
            raise ValueError(f"unknown request {kind!r}")
        height, width, *state = STEP_HEADER.unpack(read_exact(requests, STEP_HEADER.size))
        if (height, width) != tuple(image_shape[1:]):
            raise ValueError(
                f"the scene camera sends {width}x{height} images; the policy was trained on "
                f"{image_shape[2]}x{image_shape[1]}"
            )
        pixels = bytearray(read_exact(requests, height * width * 3))
        image = np.frombuffer(pixels, np.uint8).reshape(height, width, 3)
        t0 = time.perf_counter()
        action = predict_action(
            {"observation.images.scene": image, "observation.state": np.array(state, np.float32)},
            policy,
            device,
            preprocessor,
            postprocessor,
            config.use_amp,
            robot_type="inspire_rh56",
        )
        ms = (time.perf_counter() - t0) * 1000
        replies.write(REPLY.pack(*action.reshape(-1).tolist(), ms))


if __name__ == "__main__":
    sys.exit(main())
