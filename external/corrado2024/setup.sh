#!/bin/bash
# Sets up the code of Corrado & Hanna (ICLR 2024) so it runs today (Linux, e.g. a Kaggle notebook).
# Usage: bash external/corrado2024/setup.sh [WORKDIR] [exact]   (default WORKDIR: ./corrado2024_work)
#   exact: install the package versions of requirements-train.txt instead of the newest ones within the bounds below
# Creates WORKDIR/venv (Python 3.11) and WORKDIR/uda (their code, pinned + patched).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${1:-$PWD/corrado2024_work}"
mkdir -p "$WORK" && cd "$WORK" && WORK="$PWD"     # absolute from here on, so that a relative WORKDIR also works

# 1. Python 3.11 in its own venv (their stack needs numpy<1.24, which has no wheels for newer Pythons)
command -v uv >/dev/null || pip install -q uv
uv python install 3.11
[ -x venv/bin/python ] || uv venv -q -p 3.11 venv
PY="$WORK/venv/bin/python"

# 2. Their code at the exact commits we tested
[ -d uda ] || git clone -q https://github.com/Badger-RL/UnderstandingDataAugmentationForRL.git uda
git -C uda checkout -q 7997192808479ecc4e9dadb7aae8d665ab230638
[ -d panda-gym ] || git clone -q -b sb3 https://github.com/NicholasCorrado/panda-gym.git panda-gym
git -C panda-gym checkout -q 3fed800ae479865dbf621926d3950e7ccd8aeca4

# 3. Our 3 small fixes (see README): drop the unused dm_control import, add an old-gym API shim
git -C uda apply --check "$HERE/repro.patch" 2>/dev/null && git -C uda apply "$HERE/repro.patch" || echo "patch already applied"
# 3b. Our contribution: NoisyTranslateGoal (augmented copies with a controlled physical error)
git -C uda apply --check "$HERE/noisy_aug.patch" 2>/dev/null && git -C uda apply "$HERE/noisy_aug.patch" || echo "noisy_aug patch already applied"
# 3b2. Read-only diagnostics (actor saturation, critic's dependence on the action), printed every 20,000 steps
git -C uda apply --check "$HERE/actor_stats.patch" 2>/dev/null && git -C uda apply "$HERE/actor_stats.patch" || echo "actor_stats patch already applied"
# 3b'. Round 9: the learned dynamics models that model_translate_goal loads (trained by offline/train_dynamics_models.py)
mkdir -p uda/augment/rl/augmentation_functions/panda/models && cp "$HERE"/models/*.npz uda/augment/rl/augmentation_functions/panda/models/

# 3c. panda-gym: let Push and Slide take the success tolerance as an argument (--env-kwargs distance_threshold:0.10)
git -C panda-gym apply --check "$HERE/panda_gym.patch" 2>/dev/null && git -C panda-gym apply "$HERE/panda_gym.patch" || echo "panda_gym patch already applied"

# 4. Dependencies. Their repo pins none; these are the versions we found that run their code:
#    stable-baselines3 at upstream commit 5ef10c8 (Oct 2022, 1.7.0a0) - the code needs BaseAlgorithmSelf,
#    which only existed Sep-Nov 2022; gym 0.25.2 + gymnasium 0.26.3 (their panda-gym fork); numpy<1.24 (np.bool).
if [ "${2:-}" = exact ]; then
  uv pip install -q -p "$PY" "$(grep '^torch==' "$HERE/requirements-train.txt")" --index-url https://download.pytorch.org/whl/cpu
  grep -v '^#\|^torch==\|^stable-baselines3' "$HERE/requirements-train.txt" > "$WORK/pinned.txt"
  uv pip install -q -p "$PY" -r "$WORK/pinned.txt"
else
uv pip install -q -p "$PY" torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -q -p "$PY" "numpy<1.24" "pandas<2.1" "matplotlib<3.9" "scipy<1.12" pyyaml cloudpickle pybullet \
    "gym==0.25.2" "gymnasium==0.26.3" gym-notices
fi
uv pip install -q -p "$PY" --no-deps "git+https://github.com/DLR-RM/stable-baselines3.git@5ef10c8" \
    -e panda-gym -e uda/augment/my-gym -e uda
"$PY" -c "import stable_baselines3, gym, gymnasium, panda_gym, torch; print('setup OK: sb3', stable_baselines3.__version__, '| gym', gym.__version__, '| gymnasium', gymnasium.__version__, '| torch', torch.__version__)"
# keep the exact versions with the logs of every session
mkdir -p "$WORK/logs" && (uv pip freeze -p "$PY" > "$WORK/logs/versions.log" 2>/dev/null || true)
