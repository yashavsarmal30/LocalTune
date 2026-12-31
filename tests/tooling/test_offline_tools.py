# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for LocalTune pure-Python tools and example configs."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


PROJECT = Path(__file__).resolve().parents[2]
OFFLINE_DIR = PROJECT / "tools" / "offline"
EXAMPLES_DIR = PROJECT / "examples"

if str(OFFLINE_DIR) not in sys.path:
    sys.path.insert(0, str(OFFLINE_DIR))

import asset_paths  # noqa: E402
import convert_dpo_to_kto_jsonl  # noqa: E402
import qa_preference_tools  # noqa: E402


PLAN_ALLOWED_KEYS = frozenset({
    "schema",
    "objective",
    "max_memory_bytes",
    "lora_rank",
    "lora_alpha",
    "sequence_length",
    "batch_size",
    "grad_accumulation_steps",
    "seed",
})
PLAN_OBJECTIVES = frozenset({"sft_lora", "dpo_lora", "kto_lora"})


class OfflineToolsTests(unittest.TestCase):
    def setUp(self):
        private = PROJECT / ".private" / "tooling-tests"
        private.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="offline-", dir=private)
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def _touch(self, path: Path, content: str = "x") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def test_convert_dpo_to_kto_roundtrip_and_skips(self):
        dpo_path = self.base / "dpo.jsonl"
        kto_path = self.base / "kto.jsonl"
        stats_path = self.base / "stats.json"
        lines = [
            json.dumps({
                "prompt": "What is 2+2?",
                "chosen": "4",
                "rejected": "5",
                "source": "synthetic",
                "meta": {"row": 1},
            }),
            json.dumps({
                "prompt": "Capital of France?",
                "chosen": "Paris",
                "rejected": "Lyon",
            }),
            "{invalid json",
            json.dumps({"prompt": "Missing rejected", "chosen": "ok"}),
            json.dumps({"prompt": "Same", "chosen": "dup", "rejected": "dup"}),
            "",
        ]
        dpo_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(OFFLINE_DIR / "convert_dpo_to_kto_jsonl.py"),
                "--input",
                str(dpo_path),
                "--output",
                str(kto_path),
                "--stats",
                str(stats_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        self.assertEqual(stats, {
            "pairs": 2,
            "written": 4,
            "desirable": 2,
            "undesirable": 2,
            "skipped_invalid_json": 1,
            "skipped_missing_fields": 1,
            "skipped_identical": 1,
        })

        records = [
            json.loads(line)
            for line in kto_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([r["label"] for r in records], [True, True, False, False])
        self.assertEqual([r["response"] for r in records], ["4", "Paris", "5", "Lyon"])
        self.assertEqual({r["feedback_format"] for r in records}, {"kto_binary"})
        self.assertEqual(records[0]["source"], "synthetic")
        self.assertEqual(records[0]["meta"], {"row": 1})
        self.assertEqual(records[2]["source"], "synthetic")
        self.assertEqual(records[2]["meta"], {"row": 1})

        # Direct API check matches CLI output.
        api_out = self.base / "kto_api.jsonl"
        api_stats = convert_dpo_to_kto_jsonl.convert_dpo_pairs_to_kto_records(dpo_path, api_out)
        self.assertEqual(api_stats, stats)
        self.assertEqual(api_out.read_text(encoding="utf-8"), kto_path.read_text(encoding="utf-8"))

    def test_asset_paths_offline_temp_resolution(self):
        self.assertEqual(
            asset_paths.repo_root_from(str(OFFLINE_DIR / "asset_paths.py")),
            PROJECT.resolve(),
        )

        data_root = self.base / "data"
        model_root = self.base / "models"
        wt2 = data_root / "wikitext2" / "wikitext-2-raw"
        for name in ("wiki.train.raw", "wiki.valid.raw", "wiki.test.raw"):
            self._touch(wt2 / name)
        mmlu = data_root / "mmlu" / "data"
        self._touch(mmlu / "README.txt")
        self._touch(mmlu / "dev" / "abstract_algebra_dev.csv")

        qwen_dir = model_root / "Qwen3-0.6B"
        for name in ("config.json", "tokenizer.json", "vocab.json", "merges.txt"):
            self._touch(qwen_dir / name, "{}")
        shard = "model-00001-of-00001.safetensors"
        self._touch(
            qwen_dir / "model.safetensors.index.json",
            json.dumps({"weight_map": {"w": shard}}),
        )

        env = {
            "LOCALTUNE_DATA_ROOT": str(data_root),
            "LOCALTUNE_MODEL_ROOT": str(model_root),
        }
        with mock.patch.dict(os.environ, env, clear=False):
            self.assertEqual(Path(asset_paths.resolve_wikitext_dir(self.base)), wt2)
            self.assertEqual(Path(asset_paths.resolve_mmlu_dir(self.base)), mmlu)
            with self.assertRaises(FileNotFoundError):
                asset_paths.resolve_model_dir("qwen", self.base / "missing-local")

            # Complete the shard so sharded resolution succeeds.
            self._touch(qwen_dir / shard, "synthetic")
            self.assertEqual(
                Path(asset_paths.resolve_model_dir("qwen", self.base / "missing-local")),
                qwen_dir,
            )

            gpt2_local = self.base / "gpt2-local"
            for name in ("config.json", "tokenizer.json", "vocab.json", "merges.txt", "model.safetensors"):
                self._touch(gpt2_local / name, "synthetic")
            self.assertEqual(
                Path(asset_paths.resolve_model_dir("gpt2_small", gpt2_local)),
                gpt2_local,
            )

            with self.assertRaises(KeyError):
                asset_paths.resolve_model_dir("unknown_model", gpt2_local)

    def test_qa_preference_tools_pure_helpers(self):
        self.assertEqual(qa_preference_tools.compact_text("  a \n\t b  "), "a b")
        self.assertEqual(qa_preference_tools.comparable_text("Hello, World!"), "helloworld")
        self.assertEqual(
            qa_preference_tools.pick_text({"a": "  ", "b": "answer"}, ("a", "b")),
            "answer",
        )
        qa = qa_preference_tools.normalize_qa_row(
            {"question": "Sky color?", "answer": "Blue.", "gold_answer": "Blue."},
            line_no=3,
        )
        self.assertIsNotNone(qa)
        self.assertEqual((qa.prompt, qa.response, qa.gold, qa.line_no), ("Sky color?", "Blue.", "Blue.", 3))
        self.assertIsNone(qa_preference_tools.normalize_qa_row({"question": "Only q"}, 1))

        self.assertTrue(qa_preference_tools.too_similar("Hello world!", "hello world"))
        self.assertFalse(qa_preference_tools.too_similar("Paris", "Tokyo"))
        self.assertTrue(qa_preference_tools.leaks_answer("17+28=45", "45."))
        self.assertTrue(qa_preference_tools.leaks_answer("same text", "same text"))
        self.assertFalse(qa_preference_tools.leaks_answer("Lyon.", "Paris."))

        gen = qa_preference_tools.FakeNegativeGenerator("Square.")
        self.assertEqual(gen.generate("Shape?", "Round."), "Square.")
        self.assertEqual(gen.generate("Shape?", "Square."), "not Square.")

        gold = qa_preference_tools.GoldAnswerJudge()
        self.assertTrue(gold.judge("Q", "Round.", "Round.").is_correct)
        self.assertFalse(gold.judge("Q", "Square.", "Round.").is_correct)
        self.assertFalse(gold.judge("Q", "Round.", None).is_correct)

        fake = qa_preference_tools.FakeAnswerJudge()
        self.assertTrue(fake.judge("Q", "Round.").is_correct)
        self.assertFalse(fake.judge("Q", "wrong answer").is_correct)

        self.assertEqual(
            qa_preference_tools.extract_first_json_object('prefix {"k": "v{1}"} suffix {"k": 2}'),
            '{"k": "v{1}"}',
        )
        judgment = qa_preference_tools.parse_judgment_json(
            '{"is_correct": false, "confidence": 1.5, "reason": "wrong"}\nAnswer:\n{"is_correct": true}',
            "test_judge",
        )
        self.assertFalse(judgment.is_correct)
        self.assertEqual(judgment.confidence, 1.0)
        self.assertEqual(judgment.label, "unchosen")

        good = qa_preference_tools.parse_judgment_text_fallback(
            "The response is correct and answers the question.", "test_judge"
        )
        bad = qa_preference_tools.parse_judgment_text_fallback(
            "The response is incorrect and does not answer the question.", "test_judge"
        )
        self.assertTrue(good.is_correct)
        self.assertFalse(bad.is_correct)

        self.assertEqual(
            qa_preference_tools.clean_rejected_answer(
                '{"rejected": "Lyon."}\nAnswer:\nParis is the correct answer.'
            ),
            "Lyon.",
        )
        self.assertEqual(
            qa_preference_tools.clean_rejected_answer("17 plus 28 is 35.\nAnswer:\n45 is correct."),
            "17 plus 28 is 35.",
        )

        # Offline guard: nonexistent local model path must raise before any ML import.
        with self.assertRaises(FileNotFoundError):
            qa_preference_tools._load_local_qwen(str(self.base / "missing-model"), 42, "cpu")

    def test_prepare_qa_dpo_jsonl_fake_backend(self):
        qa_path = self.base / "qa.jsonl"
        out_path = self.base / "dpo.jsonl"
        stats_path = self.base / "stats.json"
        qa_path.write_text(
            "\n".join([
                json.dumps({"prompt": "Is the Earth round or square?", "response": "Round."}),
                json.dumps({"prompt": "Only prompt"}),
                json.dumps({"prompt": "Already paired", "response": "Yes.", "rejected": "No."}),
                json.dumps({"prompt": "Leaks", "response": "Square."}),
                "{bad json",
            ]) + "\n",
            encoding="utf-8",
        )

        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(OFFLINE_DIR / "prepare_qa_dpo_jsonl.py"),
                "--input",
                str(qa_path),
                "--output",
                str(out_path),
                "--backend",
                "fake",
                "--fake_rejected",
                "Square.",
                "--skip_existing_rejected",
                "--stats",
                str(stats_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["prompt"], "Is the Earth round or square?")
        self.assertEqual(rows[0]["chosen"], "Round.")
        self.assertEqual(rows[0]["rejected"], "Square.")
        self.assertEqual(rows[0]["source"], "fake_negative_generation")

        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        self.assertEqual(stats["total"], 5)
        self.assertEqual(stats["kept"], 1)
        self.assertEqual(stats["skipped_invalid_json"], 1)
        self.assertEqual(stats["skipped_missing_fields"], 1)
        self.assertEqual(stats["skipped_existing_rejected"], 1)
        self.assertEqual(stats["skipped_generation_guard"], 1)

        conflict = subprocess.run(
            [
                sys.executable,
                "-B",
                str(OFFLINE_DIR / "prepare_qa_dpo_jsonl.py"),
                "--input",
                str(qa_path),
                "--output",
                str(self.base / "conflict.jsonl"),
                "--backend",
                "fake",
                "--skip_existing_rejected",
                "--overwrite_rejected",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(conflict.returncode, 0)

    def test_example_plan_configs_match_strict_schema(self):
        config_paths = sorted(EXAMPLES_DIR.glob("*.json"))
        names = {p.name for p in config_paths}
        expected = {
            "sft.json",
            "dpo.json",
            "kto.json",
            "sft_qwen.json",
            "dpo_qwen.json",
            "kto_qwen.json",
        }
        self.assertTrue(expected.issubset(names), f"Missing examples: {expected - names}")

        for path in config_paths:
            with self.subTest(config=path.name):
                doc = json.loads(path.read_text(encoding="utf-8"))
                self.assertIsInstance(doc, dict)
                self.assertEqual(set(doc.keys()) - PLAN_ALLOWED_KEYS, set())
                self.assertEqual(doc.get("schema"), "localtune.plan.v1")
                self.assertIn(doc.get("objective"), PLAN_OBJECTIVES)

                for key in ("lora_rank", "sequence_length", "batch_size", "grad_accumulation_steps"):
                    if key in doc:
                        val = doc[key]
                        self.assertIs(type(val), int)
                        self.assertGreaterEqual(val, 1)
                        self.assertLessEqual(val, 1_000_000)

                if "lora_alpha" in doc:
                    alpha = doc["lora_alpha"]
                    self.assertIn(type(alpha), (int, float))
                    self.assertTrue(math.isfinite(alpha) and alpha > 0.0)

                for key in ("max_memory_bytes", "seed"):
                    if key in doc:
                        val = doc[key]
                        self.assertIs(type(val), int)
                        self.assertGreaterEqual(val, 0)

        for name, objective in (
            ("sft_qwen.json", "sft_lora"),
            ("dpo_qwen.json", "dpo_lora"),
            ("kto_qwen.json", "kto_lora"),
        ):
            doc = json.loads((EXAMPLES_DIR / name).read_text(encoding="utf-8"))
            self.assertEqual(doc["objective"], objective)

    def test_judge_qa_answers_gold_backend_and_grouping(self):
        qa_path = self.base / "qa_judge.jsonl"
        out_path = self.base / "judged.jsonl"
        pair_path = self.base / "pairs.jsonl"
        qa_path.write_text(
            "\n".join([
                json.dumps({"prompt": "Is Earth round?", "response": "Round.", "gold": "Round."}),
                json.dumps({"prompt": "Is Earth round?", "response": "Square.", "gold": "Round."}),
                json.dumps({"prompt": "Water boiling point?", "response": "100 C", "gold": "100 C"}),
                json.dumps({"prompt": "Water boiling point?", "response": "0 C", "gold": "100 C"}),
            ]) + "\n",
            encoding="utf-8",
        )
        res = subprocess.run(
            [
                sys.executable, "-B",
                str(OFFLINE_DIR / "judge_qa_answers.py"),
                "--input", str(qa_path),
                "--output", str(out_path),
                "--pair_output", str(pair_path),
                "--backend", "gold",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["label"] for r in rows], ["chosen", "unchosen", "chosen", "unchosen"])
        self.assertTrue(all(r["training_format"] == "single_feedback" for r in rows))
        pairs = [json.loads(line) for line in pair_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0]["chosen"], "Round.")
        self.assertEqual(pairs[0]["rejected"], "Square.")


if __name__ == "__main__":
    unittest.main()
