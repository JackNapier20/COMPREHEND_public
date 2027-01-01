import os
import re
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from common_summary_generation.summarize import generate_summary
from evaltree.prompts import SUMMARY_PROMPT, SUMMARY_SYSTEM
from evaltree.summarize import generate_cluster_summary, summarize_tree
from llm_utils import call_with_deadline, gemma_chat_text
from retrieval.blossom_matching import _extract_main_idea_llm, extract_main_ideas
from tree import Level, Node, Tree


class GemmaGenerationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"GEMMA_CHAT_MODE": "legacy"}))
        self.config = {
            "api_key": "DUMMY", "base_url": "http://gpu014:5050/v1",
            "model": "gemma-v4", "timeout_seconds": 600, "max_tokens": 1024,
        }
        self.response = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="short answer"), finish_reason="stop",
        )])

    @patch("llm_utils.time.sleep")
    @patch("llm_utils.OpenAI")
    @patch("llm_utils.call_with_deadline", wraps=call_with_deadline)
    def test_local_retry_keeps_model_output_cap_and_explicit_deadline(
        self, deadline, openai, _sleep,
    ):
        client = openai.return_value
        client.chat.completions.create.side_effect = [TimeoutError("slow"), self.response]
        text = gemma_chat_text(
            self.config, messages=[{"role": "user", "content": "prompt"}], max_tokens=512,
        )
        self.assertEqual(text, "short answer")
        self.assertEqual(openai.call_args.kwargs["timeout"].read, 600)
        self.assertEqual(openai.call_args.kwargs["timeout"].connect, 10)
        self.assertEqual(openai.call_args.kwargs["max_retries"], 0)
        self.assertEqual(client.chat.completions.create.call_count, 2)
        for request in client.chat.completions.create.call_args_list:
            self.assertEqual(request.kwargs["model"], "gemma-v4")
            self.assertEqual(request.kwargs["max_tokens"], 512)
            self.assertEqual(request.kwargs["stop"], ["<end_of_turn>"])
            self.assertEqual(request.kwargs["temperature"], 0)
            self.assertEqual(request.kwargs["extra_body"], {"ignore_eos": False})
        for invocation in deadline.call_args_list:
            self.assertEqual(invocation.kwargs["timeout_seconds"], 600)
        client.close.assert_called_once()

    @patch("llm_utils.OpenAI")
    def test_system_instructions_are_folded_without_mutating_messages(self, openai):
        messages = [
            {"role": "system", "content": "Follow instructions exactly."},
            {"role": "system", "content": "Return a common capability."},
            {"role": "user", "content": "task A and task B"},
            {"role": "assistant", "content": "previous answer"},
            {"role": "user", "content": "next task"},
        ]
        openai.return_value.chat.completions.create.return_value = self.response
        gemma_chat_text(self.config, messages=messages)
        sent = openai.return_value.chat.completions.create.call_args.kwargs["messages"]
        self.assertEqual(sent, [
            {"role": "user", "content": (
                "Follow instructions exactly.\n\nReturn a common capability.\n\ntask A and task B"
            )},
            {"role": "assistant", "content": "previous answer"},
            {"role": "user", "content": "next task"},
        ])
        self.assertEqual(len(messages), 5)
        self.assertEqual(messages[2]["content"], "task A and task B")

    @patch("llm_utils.OpenAI")
    def test_native_chat_keeps_system_turn_and_uses_checkpoint_eos(self, openai):
        messages = [
            {"role": "system", "content": "Summarize a pair."},
            {"role": "user", "content": "Task A and task B."},
        ]
        openai.return_value.chat.completions.create.return_value = self.response
        with patch.dict(os.environ, {"GEMMA_CHAT_MODE": "native"}):
            gemma_chat_text(self.config, messages=messages)
        request = openai.return_value.chat.completions.create.call_args.kwargs
        self.assertEqual(request["messages"], messages)
        self.assertNotIn("stop", request)
        self.assertEqual(request["extra_body"], {
            "ignore_eos": False,
            "chat_template_kwargs": {"enable_thinking": False},
        })

    @patch("llm_utils.OpenAI")
    def test_system_only_input_fails_before_api_call(self, openai):
        with self.assertRaisesRegex(ValueError, "precede a user"):
            gemma_chat_text(self.config, messages=[{"role": "system", "content": "prompt"}])
        openai.assert_not_called()

    @patch("llm_utils.time.sleep")
    @patch("llm_utils.OpenAI")
    def test_persistent_timeout_is_bounded_and_closes_client(self, openai, _sleep):
        client = openai.return_value
        client.chat.completions.create.side_effect = TimeoutError("slow")
        with self.assertRaisesRegex(RuntimeError, "after 2 attempts"):
            gemma_chat_text(self.config, messages=[{"role": "user", "content": "prompt"}])
        self.assertEqual(client.chat.completions.create.call_count, 2)
        client.close.assert_called_once()

    @patch("llm_utils.time.sleep")
    @patch("llm_utils.OpenAI")
    def test_truncated_generation_is_not_accepted_as_a_summary(self, openai, _sleep):
        response = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="unfinished summary"), finish_reason="length",
        )])
        client = openai.return_value
        client.chat.completions.create.return_value = response
        with self.assertRaisesRegex(RuntimeError, "after 2 attempts") as failure:
            gemma_chat_text(self.config, messages=[{"role": "user", "content": "prompt"}])
        self.assertIn("output-token limit", str(failure.exception.__cause__))
        self.assertIn("unfinished summary", str(failure.exception.__cause__))
        client.close.assert_called_once()

    @patch("llm_utils.OpenAI")
    def test_capped_main_idea_keeps_first_line_and_logs_leaf_on_resume(self, openai):
        client = openai.return_value
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content="\n Email headline \n\n More advice."),
                finish_reason="length",
            )],
        )
        tree = Tree(levels=[Level(level=0, nodes=[
            Node(id=2, prompt="Other task", mainIdea="Saved idea"),
            Node(id=137, prompt="Email task"),
        ])])
        with tempfile.TemporaryDirectory() as tmp_dir, redirect_stdout(StringIO()) as log:
            checkpoint = Path(tmp_dir) / "partial.json"
            tree.dump(checkpoint)
            resumed = Tree.load(checkpoint)
            self.assertEqual(extract_main_ideas(
                resumed.levels[0].nodes, llm_model_name="gemma",
                api_keys={"gemma": self.config},
                checkpoint_callback=lambda: resumed.dump(checkpoint),
            ), ["Saved idea", "Email headline"])
            self.assertEqual(
                [node.mainIdea for node in Tree.load(checkpoint).levels[0].nodes],
                ["Saved idea", "Email headline"],
            )
        self.assertIn("leaf_id=137 finish_reason=length", log.getvalue())
        client.chat.completions.create.assert_called_once()
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["max_tokens"], 256)
        self.assertTrue(request["messages"][0]["content"].endswith(
            "in one short sentence.\nReturn only that sentence.\nText:\nEmail task"
        ))

    @patch("retrieval.blossom_matching.gemma_chat_text")
    def test_main_idea_dispatch_bounds_batch_and_single_outputs(self, generate):
        generate.side_effect = ['["idea A", "idea B"]', "idea C"]
        keys = {"gemma": {**self.config, "main_idea_max_tokens": 768}}
        self.assertEqual(_extract_main_idea_llm(
            ["A", "B"], llm_model_name="gemma", api_keys=keys,
        ), ["idea A", "idea B"])
        self.assertEqual(_extract_main_idea_llm(
            "C", llm_model_name="gemma", api_keys=keys,
        ), "idea C")
        self.assertEqual(generate.call_args_list[0].kwargs["max_tokens"], 768)
        self.assertEqual(generate.call_args_list[1].kwargs["max_tokens"], 256)
        self.assertEqual(generate.call_args_list[1].kwargs["messages"][1]["content"], (
            "You will be given a text. Extract the single most important main idea "
            "in one short sentence.\nReturn only that sentence.\nText:\nC"
        ))

    @patch("llm_utils.OpenAI")
    def test_evaltree_copy_fallback_logs_the_node_and_preserves_greedy_prompt(self, openai):
        client = openai.return_value
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content="Writing poetry"), finish_reason="stop",
            )],
        )
        target = Node(id=334, children=[0, 1])
        saved = Node(id=457, children=[2], summary="Reading research")
        tree = Tree(levels=[
            Level(level=0, nodes=[
                Node(id=0, capability="Writing poetry"),
                Node(id=1, capability="Writing prose"),
                Node(id=2, capability="Evaluating papers"),
            ]),
            Level(level=1, nodes=[target, saved]),
        ])
        with redirect_stdout(StringIO()) as log:
            summarize_tree(
                tree, "gemma", {"gemma": self.config}, only_node_ids={334},
            )
        self.assertEqual(target.summary, "Writing poetry")
        self.assertEqual(target.prompt, target.summary)
        self.assertEqual(saved.summary, "Reading research")
        self.assertEqual(tree.config["gemma_evaltree_verbatim_fallback_node_ids"], [334])
        self.assertIn("Gemma EvalTree verbatim fallback: node_id=334", log.getvalue())
        prompt = SUMMARY_PROMPT.format(descriptions="- Writing poetry\n- Writing prose")
        system = (SUMMARY_SYSTEM + "\nCRITICAL: DO NOT copy the input descriptions "
                  "verbatim. You must synthesize them into a new gerund phrase.")
        calls = client.chat.completions.create.call_args_list
        self.assertEqual(len(calls), 3)
        for call in calls:
            self.assertEqual(call.kwargs["temperature"], 0)
            self.assertEqual(call.kwargs["messages"], [
                {"role": "user", "content": system + "\n\n" + prompt},
            ])

    @patch("evaltree.summarize.generate_text")
    def test_evaltree_fallback_yields_to_synthesis_and_other_providers_remain_strict(self, generate):
        descriptions = ["Writing poetry", "Writing prose"]
        generate.side_effect = ["Writing poetry", "Writing literature"]
        self.assertEqual(generate_cluster_summary(
            descriptions, "gemma", allow_verbatim_fallback=True,
        ), "Writing literature")
        generate.side_effect = ["Writing poetry"] * 3
        self.assertEqual(generate_cluster_summary(descriptions, "claude"), "Unknown capability")

    @patch("retrieval.blossom_matching.gemma_chat_text")
    def test_one_item_batches_use_plain_text_without_json_round_trip(self, generate):
        generate.side_effect = ["idea A", "idea B", "idea C"]
        ideas = _extract_main_idea_llm(
            ["A", "B", "C"], batch_size=1,
            llm_model_name="gemma", api_keys={"gemma": self.config},
        )
        self.assertEqual(ideas, ["idea A", "idea B", "idea C"])
        self.assertEqual(generate.call_count, 3)
        for request in generate.call_args_list:
            self.assertEqual(request.kwargs["max_tokens"], 256)
            self.assertNotIn("JSON", request.kwargs["messages"][1]["content"])

    @patch("retrieval.blossom_matching.gemma_chat_text")
    def test_final_single_item_of_larger_batch_uses_plain_text(self, generate):
        generate.side_effect = ['["idea A", "idea B"]', "idea C"]
        ideas = _extract_main_idea_llm(
            ["A", "B", "C"], batch_size=2,
            llm_model_name="gemma", api_keys={"gemma": self.config},
        )
        self.assertEqual(ideas, ["idea A", "idea B", "idea C"])
        self.assertIn("JSON", generate.call_args_list[0].kwargs["messages"][1]["content"])
        self.assertNotIn("JSON", generate.call_args_list[1].kwargs["messages"][1]["content"])

    @patch("retrieval.blossom_matching._extract_main_idea_llm")
    def test_default_gemma_main_idea_batches_are_single_item(self, extract):
        extract.side_effect = lambda texts, **_: [f"idea {text}" for text in texts]
        nodes = [Node(id=index, prompt=text) for index, text in enumerate("AB")]
        self.assertEqual(extract_main_ideas(
            nodes, llm_model_name="gemma", api_keys={"gemma": {"concurrency": 1}},
        ), ["idea A", "idea B"])
        self.assertEqual([call.args[0] for call in extract.call_args_list], [["A"], ["B"]])
        self.assertTrue(all(call.kwargs["batch_size"] == 1 for call in extract.call_args_list))

    @patch("retrieval.blossom_matching._extract_main_idea_llm")
    def test_completed_batches_survive_failure_and_are_skipped_on_resume(self, extract):
        tree = Tree(levels=[Level(level=0, nodes=[
            Node(id=0, prompt="A", mainIdea="existing A"),
            Node(id=1, prompt="B"), Node(id=2, prompt="C"),
            Node(id=3, prompt="D"), Node(id=4, prompt="E"),
        ])])
        keys = {"gemma": {"main_idea_batch_size": 2}}
        extract.side_effect = [["idea B", "idea C"], TimeoutError("slow")]
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "partial.json"
            with self.assertRaises(TimeoutError):
                extract_main_ideas(
                    tree.levels[0].nodes, llm_model_name="gemma", api_keys=keys,
                    checkpoint_callback=lambda: tree.dump(path),
                )
            saved = Tree.load(path)
            self.assertEqual(
                [node.mainIdea for node in saved.levels[0].nodes],
                ["existing A", "idea B", "idea C", None, None],
            )
            extract.reset_mock()
            extract.side_effect = None
            extract.return_value = ["idea D", "idea E"]
            ideas = extract_main_ideas(
                saved.levels[0].nodes, llm_model_name="gemma", api_keys=keys,
                checkpoint_callback=lambda: saved.dump(path),
            )
            self.assertEqual(extract.call_args.args[0], ["D", "E"])
            extract.assert_called_once()
            self.assertEqual(ideas, ["existing A", "idea B", "idea C", "idea D", "idea E"])

    @patch("retrieval.blossom_matching._extract_main_idea_llm")
    def test_concurrent_batches_keep_order_and_checkpoint_each_batch(self, extract):
        nodes = [Node(id=i, prompt=text) for i, text in enumerate("ABCDEF")]
        extract.side_effect = lambda chunk, **_: [f"idea {text}" for text in chunk]
        checkpoints = []
        ideas = extract_main_ideas(
            nodes, llm_model_name="gemma",
            api_keys={"gemma": {"main_idea_batch_size": 2, "concurrency": 3}},
            checkpoint_callback=lambda: checkpoints.append(
                [node.mainIdea for node in nodes]
            ),
        )
        self.assertEqual(ideas, [f"idea {text}" for text in "ABCDEF"])
        self.assertEqual(extract.call_count, 3)
        self.assertEqual(len(checkpoints), 3)
        for index, snapshot in enumerate(checkpoints):
            self.assertEqual(sum(idea is not None for idea in snapshot), (index + 1) * 2)
            for position, idea in enumerate(snapshot):
                if idea is not None:
                    self.assertEqual(idea, f"idea {'ABCDEF'[position]}")

    @patch("common_summary_generation.summarize.gemma_chat_text")
    def test_concurrent_pair_summaries_land_on_their_own_pairs(self, generate):
        generate.side_effect = lambda _config, *, messages: "(start)summary of {}(end)".format(
            re.search(r"pair\d A", messages[1]["content"]).group()
        )
        nodes = []
        for pair in range(3):
            a, b = 2 * pair, 2 * pair + 1
            nodes.append(Node(id=a, prompt=f"pair{pair} A", match=b, score=0.9, alive=True))
            nodes.append(Node(id=b, prompt=f"pair{pair} B", match=a, score=0.9, alive=False))
        tree = Tree(levels=[Level(level=0, nodes=nodes)], next_id=6)
        generate_summary(
            tree, 0, threshold=-1.0, model_name="gemma",
            api_keys={"gemma": {**self.config, "concurrency": 3}},
        )
        self.assertEqual(generate.call_count, 3)
        for pair in range(3):
            a, b = nodes[2 * pair], nodes[2 * pair + 1]
            self.assertIn(f"pair{pair} A", a.summary)
            self.assertEqual(a.summary, b.summary)

    @patch("common_summary_generation.summarize.gemma_chat_text")
    def test_parallel_pair_failure_preserves_other_pair_summaries(self, generate):
        def summarize(_config, *, messages):
            label = re.search(r"pair\d A", messages[1]["content"]).group()
            if label == "pair0 A":
                raise TimeoutError("slow pair")
            return f"(start)summary of {label}(end)"

        generate.side_effect = summarize
        nodes = []
        for pair in range(3):
            a, b = 2 * pair, 2 * pair + 1
            nodes.append(Node(id=a, prompt=f"pair{pair} A", match=b, score=0.9, alive=True))
            nodes.append(Node(id=b, prompt=f"pair{pair} B", match=a, score=0.9, alive=False))
        tree = Tree(levels=[Level(level=0, nodes=nodes)], next_id=6)
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "partial.json"
            with self.assertRaisesRegex(RuntimeError, "gemma failed to summarize 1 nodes"):
                generate_summary(
                    tree, 0, threshold=-1.0, model_name="gemma",
                    api_keys={"gemma": {**self.config, "concurrency": 3}},
                    checkpoint_path=path,
                )
            saved = Tree.load(path).levels[0].nodes
        self.assertIsNone(saved[0].summary)
        self.assertIsNone(saved[1].summary)
        for pair in (1, 2):
            self.assertEqual(saved[2 * pair].summary, f"summary of pair{pair} A")
            self.assertEqual(saved[2 * pair].summary, saved[2 * pair + 1].summary)

    @patch("retrieval.blossom_matching._extract_main_idea_llm")
    def test_parallel_batches_keep_main_ideas_attached_to_the_correct_nodes(self, extract):
        nodes = [Node(id=index, prompt=text) for index, text in enumerate(["A", "B", "C", "D"])]
        rendezvous = threading.Barrier(2)

        def batch(texts, **_kwargs):
            rendezvous.wait(timeout=5)
            return [f"idea {text}" for text in texts]

        extract.side_effect = batch
        checkpoints = []
        ideas = extract_main_ideas(
            nodes, llm_model_name="gemma",
            api_keys={"gemma": {"main_idea_batch_size": 2, "concurrency": 2}},
            checkpoint_callback=lambda: checkpoints.append([node.mainIdea for node in nodes]),
        )
        self.assertEqual(ideas, ["idea A", "idea B", "idea C", "idea D"])
        self.assertEqual(sum(idea is not None for idea in checkpoints[0]), 2)
        self.assertEqual(checkpoints[1], ideas)

    @patch("retrieval.blossom_matching._extract_main_idea_llm")
    def test_successful_parallel_batch_is_saved_even_when_first_batch_fails(self, extract):
        nodes = [Node(id=index, prompt=text) for index, text in enumerate("ABCD")]
        tree = Tree(levels=[Level(level=0, nodes=nodes)])
        rendezvous = threading.Barrier(2)

        def batch(texts, **_kwargs):
            rendezvous.wait(timeout=5)
            if texts[0] == "A":
                raise TimeoutError("first batch failed")
            return [f"idea {text}" for text in texts]

        extract.side_effect = batch
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "partial.json"
            with self.assertRaisesRegex(TimeoutError, "first batch failed"):
                extract_main_ideas(
                    nodes, llm_model_name="gemma",
                    api_keys={"gemma": {"main_idea_batch_size": 2, "concurrency": 2}},
                    checkpoint_callback=lambda: tree.dump(path),
                )
            saved = Tree.load(path)
        self.assertEqual([node.mainIdea for node in saved.levels[0].nodes],
                         [None, None, "idea C", "idea D"])

    @patch("retrieval.blossom_matching._extract_main_idea_llm")
    def test_invalid_batch_size_fails_before_request(self, extract):
        with self.assertRaisesRegex(ValueError, "batch size must be positive"):
            extract_main_ideas(
                [Node(id=0, prompt="A")], llm_model_name="gemma",
                api_keys={"gemma": {"main_idea_batch_size": 0}},
            )
        extract.assert_not_called()

    @patch("common_summary_generation.summarize.OpenAI")
    @patch("common_summary_generation.summarize._claude_summary_text")
    def test_strict_claude_teacher_failure_has_no_gpt_fallback(self, generate, openai):
        generate.side_effect = RuntimeError("teacher refused")
        tree = Tree(levels=[Level(level=0, nodes=[
            Node(id=0, prompt="A", match=1, score=0.9, alive=True),
            Node(id=1, prompt="B", match=0, score=0.9, alive=False),
        ])], config={"strict_summary_provider": True})
        with patch.dict("os.environ", {"CLAUDE_SUMMARY_MAX_WORKERS": "1"}):
            with self.assertRaisesRegex(RuntimeError, "teacher refused"):
                generate_summary(tree, 0, -1.0, model_name="claude", api_keys={"claude": "dummy"})
        openai.assert_not_called()
        self.assertNotIn("provider_fallbacks", tree.config)

    @patch("common_summary_generation.summarize._claude_summary_text")
    def test_parallel_strict_claude_summaries_preserve_pair_assignment(self, generate):
        generate.side_effect = lambda _key, _system, prompt: "(start)summary of {}(end)".format(
            re.search(r"pair\d A", prompt).group()
        )
        nodes = []
        for pair in range(3):
            a, b = 2 * pair, 2 * pair + 1
            nodes.extend([Node(id=a, prompt=f"pair{pair} A", match=b, score=0.9, alive=True),
                          Node(id=b, prompt=f"pair{pair} B", match=a, score=0.9, alive=False)])
        tree = Tree(levels=[Level(level=0, nodes=nodes)], config={"strict_summary_provider": True})
        with patch.dict("os.environ", {"CLAUDE_SUMMARY_MAX_WORKERS": "3"}):
            generate_summary(tree, 0, -1.0, model_name="claude", api_keys={"claude": "dummy"})
        self.assertEqual(generate.call_count, 3)
        for pair in range(3):
            self.assertEqual(nodes[2 * pair].summary, f"summary of pair{pair} A")
            self.assertEqual(nodes[2 * pair].summary, nodes[2 * pair + 1].summary)
