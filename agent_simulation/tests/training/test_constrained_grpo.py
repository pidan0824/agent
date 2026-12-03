"""Probability and grammar parity tests for the optional TRL adapter."""
import unittest
import json
import importlib.util
from types import SimpleNamespace
import numpy as np
import torch
from agent_simulation import PROJECT_ROOT
from agent_simulation.inference.requests import load_tokenizer, prompt_tokens
from agent_simulation.inference.local.qwen import QwenLocal
if importlib.util.find_spec("trl") is None:
    raise unittest.SkipTest("Install the optional rl dependencies to test GRPO integration")

from agent_simulation.training.constrained_grpo import SchemaPolicy, constrained_logps, AgentGRPOTrainer


class ProbabilityTests(unittest.TestCase):
    def test_support_normalization_gradient_and_entropy(self):
        logits = torch.tensor([[[2., 4., 100.], [5., 7., 9.]]], requires_grad=True)
        allowed = torch.tensor([[[True, True, False], [False, False, True]]])
        chosen = torch.tensor([[1, 2]])
        values, entropy = constrained_logps(logits, chosen, allowed, .9, True)
        expected = torch.log_softmax(logits[0, 0, :2] / .9, -1)[1]
        torch.testing.assert_close(values[0, 0], expected)
        self.assertEqual(values[0, 1].item(), 0.)
        self.assertEqual(entropy[0, 1].item(), 0.)
        self.assertTrue(torch.isfinite(entropy).all())
        (-values.sum()).backward()
        self.assertEqual(logits.grad[0, 0, 2].item(), 0.)
        self.assertTrue(torch.equal(logits.grad[0, 1], torch.zeros(3)))

    def test_illegal_token_is_visible(self):
        with self.assertRaisesRegex(ValueError, "outside grammar"):
            constrained_logps(torch.zeros(1, 1, 2), torch.tensor([[1]]),
                              torch.tensor([[[True, False]]]), 1.)


class AgentGrammarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_tokenizer(PROJECT_ROOT / "models/Qwen3.5-9B", local_files_only=True)
        cls.messages = [{"role": "user", "content": "请输出动作。"}]
        cls.schema = {"const": {"query": "猫"}}
        cls.case = {"student_request": {
            "messages": cls.messages, "tools": [], "final_schema": cls.schema}}
        cls.policy = SchemaPolicy(cls.tokenizer, [cls.case], 64)
        cls.prompt = prompt_tokens(cls.messages, [], cls.tokenizer)

    def test_agent_support_replay_and_eos_padding(self):
        agent = object.__new__(QwenLocal)
        agent.tokenizer, agent.max_new_tokens = self.tokenizer, 64
        agent._grammar_tokenizer = self.policy.tokens
        grammar = agent._decoding({"json_schema": self.schema})["prefix_allowed_tokens_fn"]
        sequence = self.prompt.copy()
        generated = self.tokenizer.encode(json.dumps(self.schema["const"], separators=(",", ":")), add_special_tokens=False)
        generated += [self.tokenizer.eos_token_id]
        vocab = len(self.tokenizer)
        support = self.policy.support(self.prompt, generated + [self.tokenizer.pad_token_id], vocab)
        for index, token in enumerate(generated):
            expected = np.zeros(vocab, dtype=bool)
            expected[grammar(0, torch.tensor(sequence))] = True
            np.testing.assert_array_equal(support[index], expected)
            self.assertTrue(support[index, token])
            sequence.append(token)
        self.assertEqual(int(support[-1].sum()), 1)
        self.assertTrue(support[-1, self.tokenizer.pad_token_id])
        np.testing.assert_array_equal(support, self.policy.support(
            self.prompt, generated + [self.tokenizer.pad_token_id], vocab))

    def test_trainer_forward_matches_manual_masked_probability(self):
        completion = self.tokenizer.encode(json.dumps(self.schema["const"], separators=(",", ":")), add_special_tokens=False)
        completion += [self.tokenizer.eos_token_id, self.tokenizer.pad_token_id]
        # Exercise left prompt padding and right completion padding independently.
        ids = torch.tensor([[self.tokenizer.pad_token_id] + self.prompt + completion])
        attention = torch.tensor([[0] + [1] * len(self.prompt) + [1] * (len(completion)-1) + [0]])
        vocab = len(self.tokenizer)
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.linspace(-1., 1., vocab))
            def forward(self, input_ids, **kwargs):
                return SimpleNamespace(logits=self.bias.expand(1, input_ids.size(1), -1))
        model = TinyModel()
        trainer = object.__new__(AgentGRPOTrainer)
        trainer.schema_policy = self.policy
        trainer.model_kwarg_keys, trainer.temperature = set(), .9
        logps, entropy = trainer._get_per_token_logps_and_entropies(
            model, ids, attention, len(completion), compute_entropy=True)
        allowed = torch.tensor(self.policy.support(self.prompt, completion, vocab))[None]
        expected, _ = constrained_logps(
            model.bias.expand(1, len(completion), -1), torch.tensor([completion]),
            allowed, .9)
        torch.testing.assert_close(logps, expected)
        self.assertTrue(torch.isfinite(entropy).all())
        logps.sum().backward()
        self.assertTrue(torch.isfinite(model.bias.grad).all())


if __name__ == "__main__":
    unittest.main()
