"""Offline tests for streaming measurements and answer comparisons."""

import hashlib
import io
import itertools
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
with patch.object(sys, "path", [str(BENCHMARKS), *sys.path]):
    import bench_answers
    import bench_api
    import bench_coding
    from clients import client_example


def stream(*events):
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    with (
        patch("urllib.request.urlopen", return_value=io.BytesIO(body.encode())),
        patch("time.perf_counter", side_effect=itertools.count(10, 0.25)),
    ):
        return bench_api.stream_chat_completion("http://localhost", "test", [], 1024)


def chunk(**delta):
    return {"choices": [{"delta": delta}]}


class StreamingTests(unittest.TestCase):
    def test_visible_answer_latency_and_full_hashes(self):
        reasoning = "α" * 300
        answer = "β" * 300
        result = stream(
            chunk(reasoning_content=reasoning),
            chunk(reasoning="!"),
            chunk(content=" \n"),
            chunk(content=answer),
            chunk(content="."),
        )
        self.assertEqual(result["ttft_s"], 0.25)
        self.assertEqual(result["first_content_s"], 1.0)
        for field, text in [("reasoning", reasoning + "!"), ("content", " \n" + answer + ".")]:
            self.assertEqual(result[field + "_sha256"], hashlib.sha256(text.encode()).hexdigest())

    def test_no_visible_answer(self):
        for event in [chunk(content=" \n\t"), chunk(reasoning_content="planning")]:
            with self.subTest(event=event):
                result = stream(event)
                self.assertEqual(result["ttft_s"], 0.25)
                self.assertIsNone(result["first_content_s"])

    def test_stream_error_after_partial_answer(self):
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            stream(chunk(content="partial"), {"error": {"message": "generation failed"}})


class AnswerSummaryTests(unittest.TestCase):
    def setUp(self):
        self.trials = [
            {"thinking": True, "correct": True, "total_s": 1.0},
            {"thinking": False, "correct": True, "total_s": 0.25},
            {"thinking": False, "correct": True, "total_s": 0.75},
            {"thinking": True, "correct": True, "total_s": 7.0},
        ]

    def test_speedup_uses_total_time_for_correct_answers(self):
        self.assertEqual(bench_answers.summarize(self.trials)["speedup"], 8.0)

    def test_incorrect_answer_in_either_mode_disqualifies_speedup(self):
        for i in range(len(self.trials)):
            with self.subTest(failed_index=i):
                trials = self.trials.copy()
                trials[i] = {**trials[i], "correct": False}
                self.assertNotIn("speedup", bench_answers.summarize(trials))


class CodingTests(unittest.TestCase):
    def test_client_detects_model_and_only_disables_thinking_on_request(self):
        for flags in ([], ["--no-thinking"]):
            with (
                self.subTest(flags=flags),
                patch.dict(os.environ, {}, clear=True) as env,
            ):
                env["MTPLX_BASE_URL"] = "http://localhost:8000/"
                models = io.BytesIO(b'{"data":[{"id":"local-model"}]}')
                reply = io.BytesIO(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n')
                with (
                    patch.object(sys, "argv", ["client_example.py", *flags, "hi"]),
                    patch("sys.stdout", new_callable=io.StringIO),
                    patch("urllib.request.urlopen", side_effect=[models, reply]) as urlopen,
                ):
                    client_example.main()
                request = urlopen.call_args.args[0]
                body = json.loads(request.data)
                self.assertEqual(body["model"], "local-model")
                if flags:
                    self.assertIs(body["enable_thinking"], False)
                else:
                    self.assertNotIn("enable_thinking", body)

    def test_file_text_precedes_variable_question(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.py"
            path.write_text("# π\n", encoding="utf-8")
            for question in ("What is π?", "Which language?"):
                self.assertEqual(client_example.file_prompt(path, question),
                                 f"Source file (sample.py)\n\n# π\n\n\nQuestion: {question}")

    def test_bias_uses_only_the_matching_local_inkling_tokenizer(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pack = root / "models" / "Inkling-2-Mini-Cyber-MTPLX-Example"
            pack.mkdir(parents=True)
            config = {"added_tokens_decoder": {
                "34": {"special": False, "content": "<|content_thinking|>"},
                "97": {"special": True, "content": "<|content_thinking|>"},
            }}
            (pack / "tokenizer_config.json").write_text(json.dumps(config))
            direct = client_example.direct_answer_options
            with patch.object(client_example, "__file__", str(root / "clients" / "client_example.py")):
                self.assertEqual(direct(pack.name.lower()), {"enable_thinking": False, "logit_bias": {"97": -100}})
                for other in (pack.name + "-other", "cyber-tiel", "unrecognized"):
                    self.assertEqual(direct(other), {"enable_thinking": False})

    def test_followup_comparison_excludes_cold_request(self):
        trials = [
            {"case": order, "question": i, "total_s": seconds, "correct": True, "cached_tokens": 0}
            for order, times in (("question_first", [10, 10, 10]), ("file_first", [10, 1, 1]))
            for i, seconds in enumerate(times, 1)
        ]
        result = bench_coding.summarize(trials)
        self.assertEqual(result["followup_speedup"], 10)
        self.assertEqual(result["total_speedup"], 2.5)
        trials[3]["cached_tokens"] = 100
        self.assertNotIn("followup_speedup", bench_coding.summarize(trials))
        trials[3]["cached_tokens"] = 0
        trials[0]["correct"] = False
        self.assertNotIn("total_speedup", bench_coding.summarize(trials))
        trials[-1]["correct"] = False
        self.assertNotIn("followup_speedup", bench_coding.summarize(trials))

    def test_rewrite_grades_the_entire_file_and_stop_condition(self):
        expected = "a" * 300 + "b\n"
        for answer, finish, correct in (
            (expected, "stop", True),
            (expected[:-1], "stop", True),
            (expected[:-2] + "c\n", "stop", False),
            (expected, "length", False),
        ):
            with self.subTest(finish=finish, suffix=answer[-2:]):
                body = f"data: {json.dumps({'choices': [{'delta': {'content': answer}, 'finish_reason': finish}]})}\n\n"
                with patch("urllib.request.urlopen", return_value=io.BytesIO(body.encode())), patch("builtins.print"):
                    row = bench_coding.run("http://localhost", "test", "rewrite", "edit", 1000, expected=expected)
                self.assertEqual(row["correct"], correct)
