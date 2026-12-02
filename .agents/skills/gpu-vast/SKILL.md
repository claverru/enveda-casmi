---
name: gpu-vast
description: Remote GPU on Vast.ai (paid from Vast credit) - list instances and offers, connect, sync code, run jobs, bring results back, check costs, and vet a new host. Use when the user picks Vast.ai for a job, or a task touches Vast.ai.
---

# Vast.ai GPU

Renting, stopping and destroying instances are the user's call.

## Connect

- **Find it:** `~/.local/bin/vastai show instances` lists the instances;
  `~/.local/bin/vastai ssh-url <id>` gives `ssh://root@HOST:PORT`. The address changes with every
  rental, so look it up instead of reusing an old one.
- **SSH:** `ssh -i ~/.ssh/<vast-key> -p PORT root@HOST`. Every command prints a two-line Vast
  banner; filter it with `grep -v -i "welcome\|have fun"`.
- **Copy:** `scp -P PORT` / `rsync -e "ssh -i ~/.ssh/<vast-key> -p PORT"`.
- **Offers:** `~/.local/bin/vastai search offers 'gpu_ram>=24 num_gpus=1 reliability>0.99
  datacenter=True rentable=True' -o dph_total`. `gpu_max_power` is the host's current power limit:
  ask for the card's stock limit (`gpu_max_power>=450` for an RTX 4090) to skip power-capped hosts.

## Work there

- **Sync code:** `rsync -a --exclude .git --exclude .venv --exclude __pycache__ --exclude /data
  --exclude /outputs <worktree>/ root@HOST:<worktree>/`, then `uv sync --locked` there. Keep data
  under `/workspace`, with the same relative paths as locally.
- **Run:** start every job with `ulimit -n 1048576` and `PYTHONPATH=src:.`, inside
  `tmux new-session -d -s NAME "bash SCRIPT"`, writing its log under `/workspace/outputs/logs`
  and a one-line state per step to a state file; watch with a background loop that exits on the
  state change, not with a long Monitor.
- **Check the GPU first:** `nvidia-smi` before launching anything.
- **Keep CPU free:** no conversions, downloads or other heavy jobs beside a training or a timing.
- **Bring results back:** the run directory without `last.ckpt` (delete it on the machine after
  the run).

## Credentials

Never leave a token or password on the machine. Fetch a signed download link locally (Kaggle)
and copy only the link; delete link files on both sides once the download ends.

## Costs

`~/.local/bin/vastai show user --raw` gives `credit`; `show instances --raw` gives `dph_total`,
which includes the disk. Storage bills while an instance is stopped; only destroying ends it.

## Vetting a new host

Filter offers on `gpu_max_power` first, and rent with the PyTorch (Vast) template
(`--template_hash cd01fef018f5123708641836aaedffc7`) so torch is already there: installing torch
took about 4 of the 10 minutes on 2026-12-02. Then copy `vet_host.py` from this folder, run
`pip install -q timm && python vet_host.py` (under a minute) and read it as soon as it ends. It
prints bf16 matmul, device and host-to-device bandwidth, small-kernel launch time, a 15-second
ConvNeXt-Tiny load with power, clock and "SW Power Cap" per sample, and CPU memory-copy scaling.

References from 2026-10-14: a healthy RTX PRO 6000 held about 7,700 img/s at 540 W, a healthy
RTX 5090 about 5,000 img/s at 420 W; a power-capped 5090 fell to 2,500 to 3,200 img/s at about
320 W with "SW Power Cap: Active". A healthy RTX 4090 (2026-11-30) held about 4,370 img/s at 360 W, 168 bf16
TFLOPS and 25 GB/s host-to-device. Memory copy should keep rising with processes (9 GB/s flat
starved the loader). Destroy a host that fails.
