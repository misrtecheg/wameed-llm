"""Focused synthetic tests for E1 runtime verification, raw generation and evidence."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wameed.evaluation import e1_common as common
from wameed.evaluation import e1_runtime as runtime
from model.model_wameed import WameedConfig, WameedForCausalLM


TOKENIZER_IDENTITY_HEX = hashlib.sha256(b"fake-e1-tokenizer").hexdigest()
# Synthetic fixture digest for unit tests; never a real weight or private artifact hash.
WEIGHT_SHA = hashlib.sha256(b"fake-e1-weight-fixture").hexdigest()
SPECIAL = {
    "doc_end": 0,
    "turn_end": 2,
    "pad": 0,
    "bos": 1,
    "unk": 0,
    "chat_stop": [0, 2],
    "raw_stop": [0],
}


class FakeTokenizer:
    """Character-level offline tokenizer with literal special tokens."""

    def __init__(self, merge_pairs=None, vocab_size=160):
        self.vocab_size = vocab_size
        self._special = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2}
        self._char_to_id = {chr(code): code for code in range(32, 127)}
        self._char_to_id.update({"\t": 3, "\n": 4, "\r": 5})
        self._id_to_char = {code: chr(code) for code in range(32, 127)}
        self._id_to_char.update({3: "\t", 4: "\n", 5: "\r"})
        self._merge_pairs = dict(merge_pairs or {})
        self.encode_calls = 0

    def __len__(self):
        return self.vocab_size

    def id_to_token(self, token_id):
        for literal, special_id in self._special.items():
            if token_id == special_id:
                return literal
        return self._id_to_char.get(token_id, f"<unk{token_id}>")

    def convert_ids_to_tokens(self, token_id):
        return self.id_to_token(token_id)

    def encode(self, text):
        self.encode_calls += 1
        ids = []
        position = 0
        literals = sorted(self._special.items(), key=lambda item: -len(item[0]))
        merge_items = sorted(self._merge_pairs.items(), key=lambda item: -len(item[0]))
        while position < len(text):
            matched = False
            for literal, special_id in literals:
                if text.startswith(literal, position):
                    ids.append(special_id)
                    position += len(literal)
                    matched = True
                    break
            if matched:
                continue
            for literal, token_id in merge_items:
                if text.startswith(literal, position):
                    ids.append(token_id)
                    position += len(literal)
                    matched = True
                    break
            if matched:
                continue
            char = text[position]
            if char not in self._char_to_id:
                raise KeyError(f"fake tokenizer has no token for {char!r}")
            ids.append(self._char_to_id[char])
            position += 1
        return ids

    def __call__(self, text, add_special_tokens=False, truncation=False, **kwargs):
        return {"input_ids": self.encode(text)}

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        parts = []
        for token_id in ids:
            if skip_special_tokens and token_id in (0, 1, 2):
                continue
            parts.append(self.id_to_token(token_id))
        return "".join(parts)


def make_adapter(*, prep_calls=None, overrides=None):
    def resolve_special_ids(tokenizer, strict=True):
        return dict(SPECIAL)

    def format_pretrain_input(tokenizer, text):
        return "<|im_start|>" + text

    def prepare_generation_inputs(
        tokenizer,
        text,
        max_new_tokens,
        *,
        model=None,
        max_position_embeddings=None,
        device=None,
    ):
        if prep_calls is not None:
            prep_calls.append(
                {
                    "text": text,
                    "max_new_tokens": max_new_tokens,
                    "max_position_embeddings": max_position_embeddings,
                    "device": device,
                }
            )
        ids = tokenizer.encode(text)
        limit = max_position_embeddings if max_position_embeddings is not None else 340
        if len(ids) + max_new_tokens > limit:
            raise ValueError("prompt plus budget exceeds context limit")
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        }

    def tokenizer_identity(tokenizer):
        return TOKENIZER_IDENTITY_HEX

    adapter = {
        "load_verified_native": lambda *args, **kwargs: None,
        "format_pretrain_input": format_pretrain_input,
        "prepare_generation_inputs": prepare_generation_inputs,
        "resolve_special_ids": resolve_special_ids,
        "tokenizer_identity": tokenizer_identity,
    }
    if overrides:
        adapter.update(overrides)
    return adapter


class ScriptedGenerateModel:
    def __init__(self, suffix_fn, *, training=False):
        self.suffix_fn = suffix_fn
        self.training = training
        self.calls = []
        self._param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return [self._param]

    def modules(self):
        return [self]

    def generate(self, **kwargs):
        prompt = kwargs["inputs"].tolist()[0]
        mask = kwargs["attention_mask"].tolist()[0]
        self.calls.append(
            {
                "kwargs": kwargs,
                "prompt": prompt,
                "mask": mask,
                "training_flag": self.training,
                "inference_mode": torch.is_inference_mode_enabled(),
                "torch_seed": torch.initial_seed(),
                "py_rand": random.random(),
            }
        )
        suffix = self.suffix_fn(prompt, kwargs, len(self.calls) - 1)
        return torch.tensor([prompt + list(suffix)], dtype=torch.long)


class RawOutputModel:
    def __init__(self, output):
        self.output = output
        self.training = False
        self._param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return [self._param]

    def modules(self):
        return [self]

    def generate(self, **kwargs):
        if callable(self.output):
            return self.output(kwargs)
        return self.output


class TinyRuntimeModel(torch.nn.Module):
    def __init__(self, vocab=128, hidden=4):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            use_moe=False,
            vocab_size=vocab,
            inference_rope_scaling=False,
        )
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.head = torch.nn.Linear(hidden, vocab, bias=False)
        self.register_buffer("smooth", torch.zeros(2))

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head


class RuntimeAdapterTests(unittest.TestCase):
    def test_validate_adapter_requires_all_callables(self):
        adapter = make_adapter()
        runtime.validate_adapter(adapter)
        for missing in runtime.REQUIRED_ADAPTER_FUNCTIONS:
            broken = dict(adapter)
            broken[missing] = None
            with self.assertRaises(common.E1ValidationError):
                runtime.validate_adapter(broken)
        with self.assertRaises(common.E1ValidationError):
            runtime.validate_adapter([])

    def test_require_e1_special_checks_frozen_ids(self):
        runtime.require_e1_special(dict(SPECIAL))
        for key, bad in (("doc_end", 2), ("turn_end", 0), ("pad", 2), ("bos", 0), ("unk", 2)):
            candidate = dict(SPECIAL)
            candidate[key] = bad
            with self.assertRaises(common.E1ValidationError):
                runtime.require_e1_special(candidate)
        bad_raw = dict(SPECIAL, raw_stop=[0, 2])
        with self.assertRaises(common.E1ValidationError):
            runtime.require_e1_special(bad_raw)
        bad_chat = dict(SPECIAL, chat_stop=[0])
        with self.assertRaises(common.E1ValidationError):
            runtime.require_e1_special(bad_chat)

    def test_verify_weight_file_checks_size_digest_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.pth"
            data = b"fake weights"
            path.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            result = runtime.verify_weight_file(path, len(data), digest)
            self.assertEqual(result, {"size_bytes": len(data), "sha256": digest})
            with self.assertRaises(common.E1ValidationError):
                runtime.verify_weight_file(path, len(data) + 1, digest)
            with self.assertRaises(common.E1ValidationError):
                runtime.verify_weight_file(path, len(data), "0" * 64)
            with self.assertRaises(common.E1ValidationError):
                runtime.verify_weight_file(Path(tmp) / "missing.pth", len(data), digest)

    def test_encode_and_decode_helpers_preserve_exact_text(self):
        tokenizer = FakeTokenizer()
        text = "<|im_start|>نص\tمع  مسافات\r\n"
        next_id = 130
        for char in text:
            if "\u0600" <= char <= "\u06ff" and char not in tokenizer._char_to_id:
                tokenizer._char_to_id[char] = next_id
                tokenizer._id_to_char[next_id] = char
                next_id += 1
        ids = runtime.encode_no_special_tokens(tokenizer, text)
        self.assertEqual(ids[:3], [1, 130, 131])
        self.assertEqual(runtime.decode_exact(tokenizer, ids), text)


class LoadedRuntimeVerificationTests(unittest.TestCase):
    def _fixture(self):
        tokenizer = FakeTokenizer()
        model = TinyRuntimeModel(vocab=len(tokenizer)).eval()
        adapter = make_adapter()
        resolved = SimpleNamespace(
            verified=False,
            legacy_sha256=WEIGHT_SHA,
            weight_path="C:/private/snapshot/pretrain_real.pth",
        )
        info = {
            "verified": False,
            "weight_sha256": WEIGHT_SHA,
            "weight_path": resolved.weight_path,
            "resolved": resolved,
            "tokenizer_identity_sha256": TOKENIZER_IDENTITY_HEX,
            "vocab_size_used": len(tokenizer),
            "special": dict(SPECIAL),
        }
        expected_config = {
            "hidden_size": 4,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "use_moe": False,
        }
        return tokenizer, model, adapter, info, expected_config

    def _verify(self, tokenizer, model, adapter, info, expected_config, **extra):
        options = {
            "expected_weight_sha256": WEIGHT_SHA,
            "expected_config": expected_config,
            "expected_vocab_size": len(tokenizer),
            "expected_weight_name": "pretrain_real.pth",
        }
        options.update(extra)
        return runtime.verify_loaded_runtime(model, tokenizer, info, adapter, **options)

    def test_valid_legacy_runtime_record(self):
        tokenizer, model, adapter, info, expected_config = self._fixture()
        record = self._verify(tokenizer, model, adapter, info, expected_config)
        self.assertEqual(record["weight_sha256"], WEIGHT_SHA)
        self.assertTrue(record["weight_verified_legacy"])
        self.assertEqual(record["weight_filename"], "pretrain_real.pth")
        self.assertFalse(record["model_training"])
        self.assertEqual(record["device"], "cpu")
        self.assertTrue(record["finite_tensors"])
        self.assertEqual(record["vocab_size"], 160)
        self.assertEqual(record["embedding_rows"], 160)
        self.assertEqual(record["output_head_rows"], 160)
        self.assertFalse(record["inference_rope_scaling"])
        self.assertEqual(record["parameter_count"], sum(p.numel() for p in model.parameters()))
        self.assertEqual(set(record["parameter_dtypes"]), {"torch.float32"})

    def test_rejects_non_legacy_identity_and_digest_mismatch(self):
        tokenizer, model, adapter, info, expected_config = self._fixture()
        bad = dict(info, verified=True)
        with self.assertRaises(common.E1ValidationError):
            self._verify(tokenizer, model, adapter, bad, expected_config)
        bad = dict(info, weight_sha256="0" * 64)
        with self.assertRaises(common.E1ValidationError):
            self._verify(tokenizer, model, adapter, bad, expected_config)
        bad = dict(
            info,
            resolved=SimpleNamespace(
                verified=False,
                legacy_sha256="0" * 64,
                weight_path=info["weight_path"],
            ),
        )
        with self.assertRaises(common.E1ValidationError):
            self._verify(tokenizer, model, adapter, bad, expected_config)
        bad = dict(
            info,
            resolved=SimpleNamespace(
                verified=True,
                legacy_sha256=WEIGHT_SHA,
                weight_path=info["weight_path"],
            ),
        )
        with self.assertRaises(common.E1ValidationError):
            self._verify(tokenizer, model, adapter, bad, expected_config)

    def test_rejects_wrong_or_resume_weight_filename(self):
        tokenizer, model, adapter, info, expected_config = self._fixture()
        with self.assertRaises(common.E1ValidationError):
            self._verify(
                tokenizer, model, adapter, info, expected_config, expected_weight_name="other.pth"
            )
        resume_info = dict(info, weight_path="C:/private/pretrain_real_resume.pth")
        with self.assertRaises(common.E1ValidationError):
            self._verify(
                tokenizer,
                model,
                adapter,
                resume_info,
                expected_config,
                expected_weight_name="pretrain_real_resume.pth",
            )

    def test_rejects_config_vocab_rope_and_training_state(self):
        tokenizer, model, adapter, info, expected_config = self._fixture()
        wrong_config = dict(expected_config, hidden_size=99)
        with self.assertRaises(common.E1ValidationError):
            self._verify(tokenizer, model, adapter, info, wrong_config)
        with self.assertRaises(common.E1ValidationError):
            self._verify(tokenizer, model, adapter, info, expected_config, expected_vocab_size=64)
        model.config.inference_rope_scaling = True
        with self.assertRaises(common.E1ValidationError):
            self._verify(tokenizer, model, adapter, info, expected_config)
        model.config.inference_rope_scaling = False
        model.train()
        with self.assertRaises(common.E1ValidationError):
            self._verify(tokenizer, model, adapter, info, expected_config)
        model.eval()
        model.head.train()
        with self.assertRaises(common.E1ValidationError):
            self._verify(tokenizer, model, adapter, info, expected_config)

    def test_rejects_nonfinite_tensors_and_bad_tokenizer_runtime_info(self):
        tokenizer, model, adapter, info, expected_config = self._fixture()
        with torch.no_grad():
            model.head.weight[0, 0] = float("nan")
        with self.assertRaises(common.E1ValidationError):
            self._verify(tokenizer, model, adapter, info, expected_config)

        tokenizer, model, adapter, info, expected_config = self._fixture()
        model.smooth.fill_(float("inf"))
        with self.assertRaises(common.E1ValidationError):
            self._verify(tokenizer, model, adapter, info, expected_config)

        tokenizer, model, adapter, info, expected_config = self._fixture()
        bad = dict(info, tokenizer_identity_sha256="b" * 64)
        with self.assertRaises(common.E1ValidationError):
            self._verify(tokenizer, model, adapter, bad, expected_config)
        bad = dict(info, vocab_size_used=64)
        with self.assertRaises(common.E1ValidationError):
            self._verify(tokenizer, model, adapter, bad, expected_config)
        bad_special = dict(SPECIAL, raw_stop=[0, 2])
        bad_adapter = make_adapter(overrides={"resolve_special_ids": lambda tok, strict=True: bad_special})
        with self.assertRaises(common.E1ValidationError):
            self._verify(tokenizer, model, bad_adapter, info, expected_config)


class RawPromptTests(unittest.TestCase):
    def test_276_allowed_and_prepared_with_exact_340_limit(self):
        tokenizer = FakeTokenizer()
        prep_calls = []
        adapter = make_adapter(prep_calls=prep_calls)
        prompt = "a" * 275  # one BOS + 275 tokens = 276 formatted tokens
        result = runtime.build_raw_prompt(tokenizer, adapter, prompt)
        self.assertTrue(result["eligible"])
        self.assertEqual(result["formatted_token_count"], 276)
        self.assertEqual(result["formatted_text"], "<|im_start|>" + prompt)
        self.assertEqual(result["formatted_ids"], [1] + [ord("a")] * 275)
        self.assertEqual(result["input_ids"], result["formatted_ids"])
        self.assertEqual(len(result["attention_mask"]), 276)
        self.assertTrue(all(value == 1 for value in result["attention_mask"]))
        self.assertEqual(result["remaining_context_after_budget"], 0)
        self.assertEqual(len(prep_calls), 1)
        self.assertEqual(prep_calls[0]["max_new_tokens"], 64)
        self.assertEqual(prep_calls[0]["max_position_embeddings"], 340)
        self.assertEqual(prep_calls[0]["device"], "cpu")

    def test_277_and_278_excluded_with_full_length_and_reason(self):
        tokenizer = FakeTokenizer()
        prep_calls = []
        adapter = make_adapter(prep_calls=prep_calls)
        for length in (276, 277):
            prompt = "a" * length  # formatted length is length + 1
            result = runtime.build_raw_prompt(tokenizer, adapter, prompt)
            self.assertFalse(result["eligible"])
            self.assertEqual(result["formatted_token_count"], length + 1)
            self.assertEqual(len(result["formatted_ids"]), length + 1)
            self.assertEqual(result["exclusion_reason"], "formatted_token_count_277_plus")
            self.assertIn(str(length + 1), result["exclusion_detail"])
            self.assertNotIn("input_ids", result)
        self.assertEqual(prep_calls, [])

    def test_formatted_ids_must_be_one_bos_plus_raw_tokens(self):
        tokenizer = FakeTokenizer()
        adapter = make_adapter(overrides={"format_pretrain_input": lambda tok, text: text})
        with self.assertRaises(common.E1ValidationError):
            runtime.build_raw_prompt(tokenizer, adapter, "hello")
        extra = make_adapter(
            overrides={"format_pretrain_input": lambda tok, text: "<|im_start|><|im_end|>" + text}
        )
        with self.assertRaises(common.E1ValidationError):
            runtime.build_raw_prompt(tokenizer, extra, "hello")
        with self.assertRaises(common.E1ValidationError):
            runtime.build_raw_prompt(tokenizer, make_adapter(), "")


class GenerateRawContinuationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()
        self.adapter = make_adapter()
        self.input_ids = [1, ord("H"), ord("i")]
        self.mask = [1, 1, 1]

    def _run(self, model, input_ids=None, mask=None):
        return runtime.generate_raw_continuation(
            model,
            self.tokenizer,
            self.adapter,
            input_ids=list(input_ids or self.input_ids),
            attention_mask=list(mask or self.mask),
        )

    def test_exact_generation_kwargs_seed_inference_mode_and_suffix_capture(self):
        model = ScriptedGenerateModel(lambda prompt, kwargs, call: [ord("x")] * 64)
        result = self._run(model)
        self.assertEqual(len(model.calls), 1)
        call = model.calls[0]
        kwargs = call["kwargs"]
        self.assertEqual(kwargs["inputs"].tolist(), [self.input_ids])
        self.assertEqual(kwargs["attention_mask"].tolist(), [self.mask])
        self.assertEqual(kwargs["num_return_sequences"], 1)
        self.assertIs(kwargs["do_sample"], False)
        self.assertEqual(kwargs["temperature"], 1.0)
        self.assertEqual(kwargs["top_k"], 0)
        self.assertEqual(kwargs["top_p"], 1.0)
        self.assertEqual(kwargs["repetition_penalty"], 1.0)
        self.assertEqual(kwargs["max_new_tokens"], 64)
        self.assertEqual(kwargs["eos_token_id"], [0])
        self.assertEqual(kwargs["pad_token_id"], 0)
        self.assertIsNone(kwargs["stopping_criteria"])
        self.assertTrue(call["inference_mode"])
        self.assertFalse(call["training_flag"])
        random.seed(42)
        expected_rand = random.random()
        self.assertEqual(call["torch_seed"], 42)
        self.assertEqual(call["py_rand"], expected_rand)
        self.assertEqual(result["seed"], 42)
        self.assertEqual(result["termination"], "budget")
        self.assertEqual(result["generated_ids"], [ord("x")] * 64)
        self.assertEqual(result["generated_token_count"], 64)
        self.assertEqual(result["display_text"], "x" * 64)
        self.assertEqual(result["verbatim_text"], "x" * 64)
        self.assertFalse(result["terminal_eos_excluded_from_display"])
        self.assertEqual(result["settings"]["eos_token_id"], [0])
        self.assertTrue(result["inference_mode"])
        self.assertFalse(result["model_training"])
        self.assertEqual(result["device"], "cpu")
        # The prompt is never part of the captured suffix.
        self.assertNotIn(1, result["generated_ids"])

    def test_seed_reset_per_call_and_no_shared_state(self):
        model = ScriptedGenerateModel(lambda prompt, kwargs, call: [ord("x")] * 63 + [0])
        self._run(model)
        random.seed(999)
        torch.manual_seed(999)
        self._run(model)
        self.assertEqual([c["torch_seed"] for c in model.calls], [42, 42])
        self.assertEqual(model.calls[0]["py_rand"], model.calls[1]["py_rand"])

    def test_immediate_eos_is_valid_empty_continuation(self):
        model = ScriptedGenerateModel(lambda prompt, kwargs, call: [0])
        result = self._run(model)
        self.assertEqual(result["termination"], "document_eos")
        self.assertEqual(result["generated_ids"], [0])
        self.assertEqual(result["generated_token_count"], 1)
        self.assertEqual(result["verbatim_text"], "<|endoftext|>")
        self.assertEqual(result["display_text"], "")
        self.assertTrue(result["terminal_eos_excluded_from_display"])
        self.assertEqual(
            result["visible_markers"],
            [{"position": 0, "token_id": 0, "token": "<|endoftext|>"}],
        )

    def test_eos_vs_padding_and_stop_precedence(self):
        model = ScriptedGenerateModel(lambda prompt, kwargs, call: [ord("x"), 0])
        result = self._run(model)
        self.assertEqual(result["termination"], "document_eos")
        self.assertEqual(result["verbatim_text"], "x<|endoftext|>")
        self.assertEqual(result["display_text"], "x")
        self.assertTrue(result["terminal_eos_excluded_from_display"])

        padded = ScriptedGenerateModel(lambda prompt, kwargs, call: [ord("x"), 0, 0])
        with self.assertRaises(runtime.E1RuntimeTechnicalError):
            self._run(padded)

        at_budget = ScriptedGenerateModel(lambda prompt, kwargs, call: [ord("x")] * 63 + [0])
        result = self._run(at_budget)
        self.assertEqual(result["termination"], "document_eos")
        self.assertEqual(result["generated_token_count"], 64)
        self.assertEqual(result["display_text"], "x" * 63)

    def test_turn_end_token_is_not_a_stop_and_short_return_is_error(self):
        model = ScriptedGenerateModel(
            lambda prompt, kwargs, call: [ord("x"), 2] + [ord("y")] * 62
        )
        result = self._run(model)
        self.assertEqual(result["termination"], "budget")
        self.assertFalse(result["terminal_eos_excluded_from_display"])
        self.assertIn("<|im_end|>", result["verbatim_text"])
        self.assertIn("<|im_end|>", result["display_text"])
        markers = {m["token_id"]: m for m in result["visible_markers"]}
        self.assertEqual(markers[2]["position"], 1)
        self.assertEqual(markers[2]["token"], "<|im_end|>")

        short_turn = ScriptedGenerateModel(lambda prompt, kwargs, call: [ord("x"), 2])
        with self.assertRaises(runtime.E1RuntimeTechnicalError):
            self._run(short_turn)

        short_plain = ScriptedGenerateModel(lambda prompt, kwargs, call: [ord("x"), ord("y")])
        with self.assertRaises(runtime.E1RuntimeTechnicalError):
            self._run(short_plain)

    def test_rejects_bad_returned_sequences(self):
        def output(fn):
            return RawOutputModel(fn)

        prompt_t = lambda: torch.tensor([self.input_ids], dtype=torch.long)

        cases = [
            output(lambda kwargs: "not a tensor"),
            output(lambda kwargs: torch.tensor([[1], [2]])),
            output(lambda kwargs: torch.tensor([self.input_ids], dtype=torch.long)),
            output(lambda kwargs: torch.tensor([[9] + self.input_ids + [ord("x")] * 64], dtype=torch.long)),
            output(lambda kwargs: torch.tensor([self.input_ids + [ord("x")] * 65], dtype=torch.long)),
            output(lambda kwargs: torch.tensor([[1, 72]], dtype=torch.long)),
        ]
        for model in cases:
            with self.assertRaises(runtime.E1RuntimeTechnicalError):
                self._run(model)

    def test_generate_exception_is_wrapped_and_training_model_rejected(self):
        def boom(prompt, kwargs, call):
            raise RuntimeError("simulated failure")

        model = ScriptedGenerateModel(boom)
        with self.assertRaises(runtime.E1RuntimeTechnicalError) as ctx:
            self._run(model)
        self.assertIsInstance(ctx.exception.__cause__, RuntimeError)

        training_model = ScriptedGenerateModel(lambda prompt, kwargs, call: [0], training=True)
        with self.assertRaises(common.E1ValidationError):
            self._run(training_model)
        self.assertEqual(training_model.calls, [])

    def test_frozen_seed_and_budget_validation(self):
        model = ScriptedGenerateModel(lambda prompt, kwargs, call: [0])
        with self.assertRaises(common.E1ValidationError):
            runtime.generate_raw_continuation(
                model, self.tokenizer, self.adapter,
                input_ids=self.input_ids, attention_mask=self.mask, seed=7,
            )
        with self.assertRaises(common.E1ValidationError):
            runtime.generate_raw_continuation(
                model, self.tokenizer, self.adapter,
                input_ids=self.input_ids, attention_mask=self.mask, max_new_tokens=8,
            )

    def test_real_tiny_wameed_model_has_no_training_side_effects(self):
        tokenizer = FakeTokenizer()
        config = WameedConfig(
            hidden_size=16,
            num_hidden_layers=1,
            use_moe=False,
            vocab_size=len(tokenizer),
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=340,
            flash_attn=False,
            dropout=0.0,
            inference_rope_scaling=False,
            tie_word_embeddings=True,
        )
        model = WameedForCausalLM(config).eval()
        before = {key: value.detach().clone() for key, value in model.state_dict().items()}
        result = self._run(model)
        self.assertIn(result["termination"], ("document_eos", "budget"))
        self.assertFalse(model.training)
        self.assertFalse(any(module.training for module in model.modules()))
        self.assertTrue(all(param.grad is None for param in model.parameters()))
        after = model.state_dict()
        self.assertEqual(set(before), set(after))
        for key, value in before.items():
            self.assertTrue(torch.equal(value, after[key]), key)


class EvidenceStoreTests(unittest.TestCase):
    MANIFEST = "a" * 64

    def test_append_reload_duplicate_and_format_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "outcomes.jsonl"
            store = runtime.EvidenceStore(path, self.MANIFEST)
            record = {
                "manifest_hash": self.MANIFEST,
                "case_id": "c1",
                "status": "completed",
                "display_text": "نص",
            }
            store.append(record)
            self.assertEqual(store.status_counts(), {"completed": 1})
            reloaded = runtime.EvidenceStore(path, self.MANIFEST)
            self.assertEqual(reloaded.records(), [record])
            with self.assertRaises(common.E1ValidationError):
                reloaded.append(record)
            with self.assertRaises(common.E1ValidationError):
                reloaded.append(dict(record, case_id="c2", manifest_hash="b" * 64))
            with self.assertRaises(common.E1ValidationError):
                reloaded.append(dict(record, case_id="c2", status="unknown"))
            self.assertTrue(path.read_bytes().endswith(b"\n"))

            incomplete = Path(tmp) / "incomplete.jsonl"
            incomplete.write_bytes(b'{"manifest_hash":"' + self.MANIFEST.encode() + b'","case_id":"c1"')
            with self.assertRaises(common.E1ValidationError):
                runtime.EvidenceStore(incomplete, self.MANIFEST)
            malformed = Path(tmp) / "malformed.jsonl"
            malformed.write_text("{bad}\n", encoding="utf-8")
            with self.assertRaises(common.E1ValidationError):
                runtime.EvidenceStore(malformed, self.MANIFEST)
            wrong_manifest = Path(tmp) / "wrong.jsonl"
            wrong_manifest.write_text(json.dumps(dict(record, manifest_hash="b" * 64)) + "\n", encoding="utf-8")
            with self.assertRaises(common.E1ValidationError):
                runtime.EvidenceStore(wrong_manifest, self.MANIFEST)
            duplicate = Path(tmp) / "dup.jsonl"
            line = json.dumps(record, ensure_ascii=False) + "\n"
            duplicate.write_text(line + line, encoding="utf-8")
            with self.assertRaises(common.E1ValidationError):
                runtime.EvidenceStore(duplicate, self.MANIFEST)

    def test_progress_log_has_counts_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.jsonl"
            log = runtime.ProgressLog(path)
            log.record(completed=2, excluded=1, technical_errors=0, total=5, timestamp="t0")
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(
                rows,
                [
                    {
                        "timestamp": "t0",
                        "completed": 2,
                        "excluded": 1,
                        "technical_errors": 0,
                        "recorded": 3,
                        "total": 5,
                    }
                ],
            )

    def test_run_free_generation_cases_outcomes_progress_and_refusals(self):
        tokenizer = FakeTokenizer()
        prep_calls = []
        adapter = make_adapter(prep_calls=prep_calls)

        def suffix(prompt, kwargs, call):
            if prompt[-1] == ord("e"):
                raise RuntimeError("simulated generate failure")
            return [ord("H")] * 63 + [0]

        model = ScriptedGenerateModel(suffix)
        cases = [
            {"case_id": "c1", "task": "toy", "source": "synthetic", "category": "msa", "prompt": "Hi"},
            {"case_id": "c2", "task": "toy", "source": "synthetic", "category": "msa", "prompt": "a" * 276},
            {"case_id": "c3", "task": "toy", "source": "synthetic", "category": "msa", "prompt": "Bye"},
        ]
        ticks = iter([f"t{i}" for i in range(20)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "outcomes.jsonl"
            progress_path = Path(tmp) / "progress.jsonl"
            store = runtime.EvidenceStore(path, self.MANIFEST)
            progress = runtime.ProgressLog(progress_path)
            summary = runtime.run_free_generation_cases(
                cases, model, tokenizer, adapter, store,
                progress=progress, clock=lambda: next(ticks),
            )
            self.assertEqual(summary["total_manifest_cases"], 3)
            self.assertEqual(summary["processed_this_call"], 3)
            self.assertEqual(summary["completed"], 1)
            self.assertEqual(summary["excluded"], 1)
            self.assertEqual(summary["technical_error"], 1)
            self.assertEqual(summary["recorded_total"], 3)
            self.assertEqual(len(model.calls), 2)

            records = {record["case_id"]: record for record in store.records()}
            self.assertEqual(records["c1"]["status"], "completed")
            self.assertEqual(records["c1"]["generated_token_count"], 64)
            self.assertEqual(records["c1"]["termination"], "document_eos")
            self.assertEqual(records["c1"]["display_text"], "H" * 63)
            self.assertEqual(records["c1"]["prompt_text"], "Hi")
            self.assertEqual(records["c1"]["task"], "toy")
            self.assertEqual(records["c1"]["max_position_embeddings"], 340)
            self.assertEqual(records["c1"]["max_new_tokens"], 64)
            self.assertEqual(records["c1"]["seed"], 42)
            self.assertEqual(records["c2"]["status"], "excluded")
            self.assertEqual(records["c2"]["formatted_token_count"], 277)
            self.assertEqual(len(records["c2"]["formatted_ids"]), 277)
            self.assertEqual(records["c2"]["exclusion_reason"], "formatted_token_count_277_plus")
            self.assertNotIn("generated_ids", records["c2"])
            self.assertEqual(records["c3"]["status"], "technical_error")
            self.assertEqual(records["c3"]["error_type"], "E1RuntimeTechnicalError")
            self.assertIn("simulated generate failure", records["c3"]["error_message"])
            self.assertNotIn("generated_ids", records["c3"])
            for record in records.values():
                self.assertEqual(record["manifest_hash"], self.MANIFEST)

            progress_rows = [json.loads(line) for line in progress_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(progress_rows), 4)
            for row in progress_rows:
                self.assertEqual(
                    set(row),
                    {"timestamp", "completed", "excluded", "technical_errors", "recorded", "total"},
                )
            progress_text = progress_path.read_text(encoding="utf-8")
            self.assertNotIn("Hi", progress_text)
            self.assertNotIn("Bye", progress_text)
            self.assertEqual(progress_rows[-1]["completed"], 1)
            self.assertEqual(progress_rows[-1]["excluded"], 1)
            self.assertEqual(progress_rows[-1]["technical_errors"], 1)
            self.assertEqual(progress_rows[-1]["recorded"], 3)

            with self.assertRaises(common.E1ValidationError):
                runtime.run_free_generation_cases(cases, model, tokenizer, adapter, store)
            with self.assertRaises(common.E1ValidationError):
                runtime.run_free_generation_cases(
                    cases, model, tokenizer, adapter, store, allow_resume=True
                )
            self.assertEqual(len(model.calls), 2)

    def test_resume_only_processes_pending_and_never_retries_recorded_technical_error(self):
        tokenizer = FakeTokenizer()
        adapter = make_adapter()
        model = ScriptedGenerateModel(lambda prompt, kwargs, call: [ord("H")] * 63 + [0])
        cases = [
            {"case_id": "c1", "task": "toy", "source": "synthetic", "prompt": "Hi"},
            {"case_id": "c2", "task": "toy", "source": "synthetic", "prompt": "Ok"},
            {"case_id": "c3", "task": "toy", "source": "synthetic", "prompt": "Go"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "outcomes.jsonl"
            store = runtime.EvidenceStore(path, self.MANIFEST)
            runtime.run_free_generation_cases([cases[0]], model, tokenizer, adapter, store)
            self.assertEqual(len(model.calls), 1)
            original_c1 = store.get("c1")
            store.append(
                {
                    "manifest_hash": self.MANIFEST,
                    "case_id": "c2",
                    "status": "technical_error",
                    "error_type": "RuntimeError",
                    "error_message": "preserved technical error",
                }
            )
            summary = runtime.run_free_generation_cases(
                cases, model, tokenizer, adapter, store, allow_resume=True
            )
            self.assertEqual(len(model.calls), 2)  # only c3 generated on resume
            self.assertEqual(summary["already_recorded_before_call"], 2)
            self.assertEqual(summary["processed_this_call"], 1)
            self.assertEqual(store.status_counts(), {"completed": 2, "technical_error": 1})
            self.assertEqual(store.get("c1"), original_c1)
            self.assertEqual(store.get("c2")["error_message"], "preserved technical error")
            self.assertEqual(store.get("c3")["status"], "completed")

    def test_manifest_validation_happens_before_any_append(self):
        tokenizer = FakeTokenizer()
        adapter = make_adapter()
        model = ScriptedGenerateModel(lambda prompt, kwargs, call: [0])
        with tempfile.TemporaryDirectory() as tmp:
            store = runtime.EvidenceStore(Path(tmp) / "outcomes.jsonl", self.MANIFEST)
            with self.assertRaises(common.E1ValidationError):
                runtime.run_free_generation_cases(
                    [
                        {"case_id": "dup", "prompt": "a"},
                        {"case_id": "dup", "prompt": "b"},
                    ],
                    model, tokenizer, adapter, store,
                )
            with self.assertRaises(common.E1ValidationError):
                runtime.run_free_generation_cases(
                    [{"case_id": "c1", "prompt": ""}], model, tokenizer, adapter, store
                )
            self.assertEqual(store.records(), [])
            self.assertEqual(model.calls, [])


class ScriptAdapterTests(unittest.TestCase):
    def test_build_runtime_adapter_supplies_reviewed_helpers(self):
        from trainer.runtime_resolution import (
            format_pretrain_input,
            load_verified_native,
            prepare_generation_inputs,
            resolve_special_ids,
        )
        from trainer.trainer_utils import tokenizer_identity

        spec = importlib.util.spec_from_file_location(
            "e1_script_adapter", ROOT / "scripts" / "eval_e1.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        adapter = module.build_runtime_adapter()
        self.assertIs(adapter["load_verified_native"], load_verified_native)
        self.assertIs(adapter["format_pretrain_input"], format_pretrain_input)
        self.assertIs(adapter["prepare_generation_inputs"], prepare_generation_inputs)
        self.assertIs(adapter["resolve_special_ids"], resolve_special_ids)
        self.assertIs(adapter["tokenizer_identity"], tokenizer_identity)

    def test_load_verified_base_passes_frozen_e1_arguments(self):
        spec = importlib.util.spec_from_file_location(
            "e1_script_adapter", ROOT / "scripts" / "eval_e1.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        captured = {}

        def fake_loader(save_dir, weight, **kwargs):
            captured["save_dir"] = save_dir
            captured["weight"] = weight
            captured["kwargs"] = kwargs
            return "loaded"

        result = module.load_verified_base(
            "C:/private/snapshot",
            tokenizer_path="model",
            expected_legacy_sha256="c" * 64,
            adapter={"load_verified_native": fake_loader},
        )
        self.assertEqual(result, "loaded")
        self.assertEqual(captured["save_dir"], "C:/private/snapshot")
        self.assertEqual(captured["weight"], "pretrain_real")
        kwargs = captured["kwargs"]
        self.assertEqual(kwargs["device"], "cpu")
        self.assertEqual(kwargs["tokenizer_path"], "model")
        self.assertEqual(kwargs["hidden_size"], 384)
        self.assertEqual(kwargs["use_moe"], False)
        self.assertEqual(kwargs["expected_stage"], "pretrain")
        self.assertEqual(kwargs["allow_legacy"], True)
        self.assertEqual(kwargs["strict"], True)
        self.assertEqual(kwargs["inference_rope_scaling"], False)
        self.assertEqual(kwargs["num_hidden_layers"], 6)
        self.assertEqual(kwargs["num_attention_heads"], 8)
        self.assertEqual(kwargs["num_key_value_heads"], 4)
        self.assertEqual(kwargs["expected_legacy_sha256"], "c" * 64)
        with self.assertRaises(ValueError):
            module.load_verified_base(
                "snapshot",
                tokenizer_path="model",
                expected_legacy_sha256="short",
                adapter={"load_verified_native": fake_loader},
            )


if __name__ == "__main__":
    unittest.main()
