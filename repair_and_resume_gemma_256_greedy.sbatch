#!/bin/bash
#SBATCH --job-name=gemma-evaltree-copy-repair
#SBATCH --gpus=1
#SBATCH --mem=8192
#SBATCH -p gpu-preempt
#SBATCH -t 4:00:00
#SBATCH -o ./slurm_output_j/slurm-%j.out
#SBATCH -e ./slurm_output_j/slurm-%j-error.out
#SBATCH --qos=short

set -euo pipefail
cd "${COMPREHEND_REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

# Use the existing .env and force local embeddings onto CPU.
unset GEMMA_MODEL GEMMA_BASE_URL
export GEMMA_CHAT_MODE=legacy
export GEMMA_MAIN_IDEA_BATCH_SIZE=1
export SUMMARY_GENERATION_PROVIDER=gemma
export CUDA_VISIBLE_DEVICES=""

exec ./myenv/bin/python -u - <<'PY'
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from evaltree.summarize import summarize_tree
from experiments.evaltree_k_sensitivity import _write_complete
from main import API_KEYS
from tree import Tree


def invalid(text):
    cleaned = (text or "").strip()
    return not cleaned or cleaned.lower() == "unknown capability" or cleaned.startswith("Error:")


targets = {334, 457}
tag_pattern = os.environ.get("GEMMA_RUN_TAG") or "gemma3-v8-rebuild-*"
matches = []
for path in sorted(Path("hpc_gemma_outputs").glob(f"{tag_pattern}/*/evaltree_k2.json")):
    if path.parent.name not in {"WB256", "UF256"}:
        continue
    tree = Tree.load(path)
    if tree.config.get("status") == "complete":
        continue
    bad = {
        node.id for level in tree.levels[1:] for node in level.nodes
        if invalid(node.summary or node.prompt)
    }
    if bad == targets:
        matches.append((path, tree))

if len(matches) != 1:
    print("Matching checkpoints:", *(str(path) for path, _ in matches), sep="\n")
    raise SystemExit("Set GEMMA_RUN_TAG to the exact failed run with invalid nodes 334 and 457.")

path, tree = matches[0]
tag = path.parent.parent.name
backup = path.with_name("evaltree_k2.before-copy-repair-334-457.json")
if backup.exists():
    raise SystemExit(f"Backup already exists: {backup}")

gemma = API_KEYS["gemma"]
if gemma["model"] != tree.config.get("summary_model"):
    raise SystemExit("The model in .env differs from the saved tree's model.")

original = path.read_bytes()
nodes = {node.id: node for level in tree.levels for node in level.nodes}
affected = set(targets)
pending = list(targets)
while pending:
    for parent_id in nodes[pending.pop()].parent:
        if parent_id not in affected:
            affected.add(parent_id)
            pending.append(parent_id)

print(f"Repairing {path} at temperature 0")
print(f"Nodes to regenerate: {sorted(affected)}")
summarize_tree(tree, model_name="gemma", api_keys=API_KEYS, only_node_ids=affected)
tree.config.setdefault("evaltree_summary_repairs", []).append({
    "temperature": 0,
    "retried_node_ids": sorted(targets),
    "regenerated_ancestor_ids": sorted(affected - targets),
    "verbatim_fallback_node_ids": sorted(
        affected.intersection(tree.config.get("gemma_evaltree_verbatim_fallback_node_ids", []))
    ),
})
with TemporaryDirectory(dir=path.parent) as tmp:
    repaired = Path(tmp) / path.name
    _write_complete(tree, repaired)
    if path.read_bytes() != original:
        raise SystemExit("The checkpoint changed during repair. Stopping.")
    with backup.open("xb") as handle:
        handle.write(original)
    repaired.replace(path)

print(f"Backup: {backup}")
print(f"Run tag: {tag}")
resume_env = {
    **os.environ,
    "GEMMA_RUN_TAG": tag,
    "GEMMA_INCLUDE_EVALTREE": "1",
    "GEMMA_MODEL": gemma["model"],
}
os.execvpe("bash", ["bash", "./script_gemma_256.sh"], resume_env)
PY
