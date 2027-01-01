"""Cluster summaries: one broad gerund phrase per internal node, generated
bottom-up so each parent summarizes its children's summaries/capabilities."""

from concurrent.futures import ThreadPoolExecutor
import os

from evaltree.llm import generate_text
from evaltree.prompts import SUMMARY_PROMPT, SUMMARY_SYSTEM
from tree import Tree


def _copies_description(summary: str, descriptions) -> bool:
    lowered = summary.lower()
    return any(lowered in (d.strip().lower(), f"- {d.strip().lower()}")
               for d in descriptions)


def generate_cluster_summary(descriptions, model_name: str = "claude",
                             api_keys: dict = None, *,
                             allow_verbatim_fallback: bool = False) -> str:
    """One gerund phrase summarizing a list of capability descriptions.
    Retries when the model copies an input verbatim."""
    if not descriptions:
        return "Unknown capability"
    desc_str = "\n".join(f"- {d}" for d in descriptions)
    prompt = SUMMARY_PROMPT.format(descriptions=desc_str)
    system = (SUMMARY_SYSTEM + "\nCRITICAL: DO NOT copy the input descriptions "
              "verbatim. You must synthesize them into a new gerund phrase.")

    copied_summary = None
    for attempt in range(3):
        try:
            summary = generate_text(prompt, system, model_name=model_name,
                                    api_keys=api_keys).strip().strip('"')
            if allow_verbatim_fallback:
                summary = summary.strip()
                if not summary or summary.lower() == "unknown capability" or summary.startswith("Error:"):
                    raise ValueError("Missing or error summary.")
            if _copies_description(summary, descriptions):
                if allow_verbatim_fallback and copied_summary is None:
                    copied_summary = summary
                raise ValueError("Verbatim copy detected.")
            return summary
        except Exception as e:
            print(f"Error generating cluster summary (attempt {attempt + 1}): {e}")
    return copied_summary or "Unknown capability"


def summarize_tree(tree: Tree, model_name: str = "claude", api_keys: dict = None,
                   *, only_node_ids: set[int] | None = None) -> None:
    """Populates summary (and prompt, which downstream code reads) for every
    internal node, level by level from the bottom up."""
    node_map = {n.id: n for lvl in tree.levels for n in lvl.nodes}
    workers = max(1, int(os.environ.get("EVALTREE_SUMMARY_MAX_WORKERS", "1")))
    fallback_key = "gemma_evaltree_verbatim_fallback_node_ids"
    fallback_ids = set(tree.config.get(fallback_key, []))
    for lvl in tree.levels[1:]:
        pending = []
        for node in lvl.nodes:
            if only_node_ids is not None and node.id not in only_node_ids:
                continue
            fallback_ids.discard(node.id)
            child_texts = []
            for cid in node.children:
                child = node_map.get(cid)
                if child is None:
                    continue
                text = child.summary or child.capability or child.prompt
                if text:
                    child_texts.append(text)
            if not child_texts:
                node.summary = "Unknown capability"
                continue
            pending.append((node, child_texts))

        def summarize(item):
            node, child_texts = item
            summary = generate_cluster_summary(
                child_texts,
                model_name=model_name,
                api_keys=api_keys,
                allow_verbatim_fallback=model_name == "gemma",
            )
            return node, child_texts, summary

        if workers > 1 and len(pending) > 1:
            with ThreadPoolExecutor(
                max_workers=min(workers, len(pending))
            ) as executor:
                completed = list(executor.map(summarize, pending))
        else:
            completed = [summarize(item) for item in pending]

        for node, child_texts, summary in completed:
            node.summary = summary
            node.prompt = node.summary
            if (model_name == "gemma" and summary != "Unknown capability"
                    and _copies_description(summary, child_texts)):
                fallback_ids.add(node.id)
                print(f"Gemma EvalTree verbatim fallback: node_id={node.id} level={lvl.level}")
            print(f"Node {node.id} (L{lvl.level}) summary: {node.summary}")

    if model_name == "gemma":
        if fallback_ids:
            tree.config[fallback_key] = sorted(fallback_ids)
        else:
            tree.config.pop(fallback_key, None)
