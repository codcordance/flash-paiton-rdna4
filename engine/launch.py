#!/usr/bin/env python3
"""Launch Qwen3.8-27B W3Rot-SB + DFlash2 with the RDNA4 HIP overlay.

@author Concordance / Remy SIAHAAN (https://github.com/codcordance), with the help of Gemini 4 Neon
"""

from __future__ import annotations

import argparse
import grp
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
PROFILE = ROOT / "profile.json"
START = """
mkdir -p /cache/aiter
for module in /usr/local/lib/python3.14/dist-packages/aiter/jit/*.so; do
    [ -f "$module" ] || continue
    ln -sfn "$module" "/cache/aiter/$(basename "$module")"
done
exec /usr/local/bin/paiton-qwen38 "$@"
""".strip()


def _set_flag(args: list[str], flag: str, value: str) -> None:
    if flag in args:
        args[args.index(flag) + 1] = value
    else:
        args.extend([flag, value])


def docker_command(options: argparse.Namespace, profile: dict) -> list[str]:
    command = [
        "docker", "run", "--rm", "--pull=never", "--read-only",
        "--device", "/dev/kfd", "--device", "/dev/dri",
        "--group-add", "video", "--ipc", "host",
        "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=512m",
        "--publish", f"{options.bind}:{options.port}:8000",
    ]
    try:
        render_gid = str(grp.getgrnam("render").gr_gid)
        command += ["--group-add", render_gid]
    except KeyError:
        pass
    if options.name:
        command += ["--name", options.name]
    if os.environ.get("VLLM_API_KEY"):
        command += ["--env", "VLLM_API_KEY"]

    engine_args = list(profile["engine_args"])
    if options.context:
        _set_flag(engine_args, "--max-model-len", str(options.context))
        spec_idx = engine_args.index("--speculative-config") + 1
        spec = json.loads(engine_args[spec_idx])
        spec["max_model_len"] = options.context
        engine_args[spec_idx] = json.dumps(spec, separators=(",", ":"))
    if options.max_num_seqs:
        _set_flag(engine_args, "--max-num-seqs", str(options.max_num_seqs))
        cap_sizes = [1, 2, 4] + [8 * i for i in range(1, options.max_num_seqs + 1)]
        comp_idx = engine_args.index("--compilation-config") + 1
        comp = json.loads(engine_args[comp_idx])
        comp["cudagraph_capture_sizes"] = cap_sizes
        engine_args[comp_idx] = json.dumps(comp, separators=(",", ":"))

    bootstrap = profile["bootstrap_mount"]
    command += [
        "--volume", f"{ROOT}:/opt/engine:ro",
        "--volume", f"{ROOT / bootstrap['source_relative']}:{bootstrap['container_path']}:ro",
        "--volume", f"{options.target.resolve()}:{profile['models']['target']['container_path']}:ro",
        "--volume", f"{options.w3_overlay.resolve()}:{profile['models']['w3_overlay']['container_path']}:ro",
        "--volume", f"{options.draft.resolve()}:{profile['models']['draft']['container_path']}:ro",
        "--volume", f"{options.cache.resolve()}:/cache:rw",
    ]
    for name, value in profile["environment"].items():
        command += ["--env", f"{name}={value}"]

    return [
        *command,
        "--entrypoint", "/bin/sh",
        profile["image"],
        "-ec", START, "paiton-qwen38",
        *engine_args,
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True, help="Qwen3.8-27B base model directory")
    parser.add_argument("--w3-overlay", type=Path, required=True, help="W3Rot-SB weights directory (747e10e)")
    parser.add_argument("--draft", type=Path, required=True, help="DFlash2 FP8 drafter directory")
    parser.add_argument("--cache", type=Path, default=Path("engine-cache"), help="Writable runtime compile cache")
    parser.add_argument("--name", default="qwen38-rdna4", help="Docker container name")
    parser.add_argument("--bind", type=IPv4Address, default=IPv4Address("127.0.0.1"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--context", type=int, help="Override --max-model-len")
    parser.add_argument("--max-num-seqs", type=int, help="Override --max-num-seqs")
    parser.add_argument("--dry-run", action="store_true", help="Print the Docker command and exit")
    options = parser.parse_args()

    if not 1 <= options.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not options.bind.is_loopback and not options.dry_run and not os.environ.get("VLLM_API_KEY"):
        parser.error("Set VLLM_API_KEY before binding outside loopback")

    profile = json.loads(PROFILE.read_text())
    cmd = docker_command(options, profile)
    if options.dry_run:
        print(shlex.join(cmd))
        return 0

    bin_dir = ROOT / "bin"
    if not bin_dir.is_dir() or not list(bin_dir.glob("*.so")):
        raise SystemExit(
            f"Missing compiled kernels in {bin_dir}. Run engine/kernels/build.sh inside the ROCm container first."
        )
    options.cache.mkdir(parents=True, exist_ok=True)
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
