"""Agent grammar adapter for text-only, single-device TRL GRPO.

TRL owns sampling groups, advantages, KL, clipping and optimization. This module
only supplies production grammar sampling and its matching conditional log-probs.
"""
from collections import OrderedDict
import numpy as np
import torch

from agent_simulation.data.common import require
from agent_simulation.inference.requests import prompt_tokens
from agent_simulation.inference.local.qwen import action_parser, build_prefix_allowed_tokens_fn


def constrained_logps(logits, token_ids, allowed, temperature, compute_entropy=False):
    """Normalize over legal tokens; illegal logits have exactly zero gradient."""
    require(temperature > 0, "Positive sampling temperature required")
    require(bool(allowed.gather(-1, token_ids.unsqueeze(-1)).all()), "Token outside grammar support")
    masked = (logits.float() / temperature).masked_fill(~allowed, -torch.inf)
    normalizer = torch.logsumexp(masked, dim=-1)
    selected = masked.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1) - normalizer
    entropy = None
    if compute_entropy:
        with torch.no_grad():
            # Avoid 0 * -inf in the usual entropy expression.
            entropy = normalizer.detach() - (
                masked.softmax(-1) * masked.masked_fill(~allowed, 0)
            ).sum(-1)
    return selected, entropy


class SchemaPolicy:
    def __init__(self, tokenizer, cases, max_new_tokens, sampling_batch_size=8):
        from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
        require(sampling_batch_size > 0, "Positive sampling batch size required")
        self.sampling_batch_size = sampling_batch_size
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.tokens = build_token_enforcer_tokenizer_data(tokenizer)
        self.schemas = {}
        for case in cases:
            request = case["student_request"]
            require(not request["tools"], "This GRPO adapter supports final text decisions only")
            ids = tuple(prompt_tokens(request["messages"], [], tokenizer))
            schema = request["final_schema"]
            require(ids not in self.schemas or self.schemas[ids] == schema, "Conflicting prompt contracts")
            self.schemas[ids] = schema
        # Packed masks avoid retaining large per-token Python lists between passes.
        self._support_cache = OrderedDict()

    def grammar(self, prompt):
        require(tuple(prompt) in self.schemas, "Unknown frozen prompt")
        return build_prefix_allowed_tokens_fn(self.tokens, action_parser(
            self.schemas[tuple(prompt)], self.max_new_tokens, self.tokens.tokenizer_alphabet))

    def support(self, prompt, completion, vocab_size):
        key = (tuple(prompt), tuple(completion), vocab_size)
        if key not in self._support_cache:
            grammar = self.grammar(prompt)
            sequence = list(prompt)
            packed = []
            finished = False
            for token in completion:
                allowed = [token] if finished else grammar(0, torch.tensor(sequence))
                require(token in allowed, f"Generated token {token} is outside Agent grammar")
                row = np.zeros(vocab_size, dtype=np.bool_)
                row[allowed] = True
                packed.append(np.packbits(row))
                sequence.append(token)
                finished |= token == self.tokenizer.eos_token_id
            self._support_cache[key] = np.stack(packed)
            if len(self._support_cache) > 8:
                self._support_cache.popitem(last=False)
        self._support_cache.move_to_end(key)
        return np.unpackbits(self._support_cache[key], axis=-1, count=vocab_size).astype(bool)

    def sample(self, model, prompts, *, temperature=None):
        require(prompts, "No prompts supplied")
        return [completion
                for start in range(0, len(prompts), self.sampling_batch_size)
                for completion in self._sample_batch(model, prompts[start:start+self.sampling_batch_size],
                                                     temperature=temperature)]

    def _sample_batch(self, model, prompts, *, temperature=None):
        """Same Agent parser; stochastic for GRPO, greedy for deployment evaluation."""
        require(prompts, "No prompts supplied")
        width = max(map(len, prompts))
        device = next(model.parameters()).device
        pad = self.tokenizer.pad_token_id
        eos = self.tokenizer.eos_token_id
        ids = torch.tensor([[pad] * (width-len(p)) + list(p) for p in prompts], device=device)
        mask = torch.tensor([[0] * (width-len(p)) + [1] * len(p) for p in prompts], device=device)
        grammars = [self.grammar(p) for p in prompts]

        def allowed(row, tokens):
            if len(tokens) > width and int(tokens[-1]) in {pad, eos}:
                return [eos]
            return grammars[row](row, tokens)

        kwargs = dict(do_sample=temperature is not None)
        if temperature is not None:
            kwargs.update(temperature=temperature, top_p=1., top_k=0)
        with torch.no_grad():
            output = model.generate(input_ids=ids, attention_mask=mask,
                max_new_tokens=self.max_new_tokens, prefix_allowed_tokens_fn=allowed,
                eos_token_id=eos, pad_token_id=pad, use_cache=True,
                disable_compile=True, **kwargs)
        completions = []
        for row in output[:, width:].tolist():
            completions.append(row[:row.index(eos)+1] if eos in row else row)
        return completions

    def rollout(self, prompts, trainer):
        from trl.models import unwrap_model_for_generation
        from trl.models.utils import disable_gradient_checkpointing
        require(not trainer.use_vllm and trainer.accelerator.num_processes == 1,
                "This grammar adapter is for single-device Transformers")
        ids = [prompt_tokens(p, [], self.tokenizer) for p in prompts]
        was_training = trainer.model.training
        try:
            trainer.model.eval()
            with unwrap_model_for_generation(trainer.model_wrapped, trainer.accelerator) as model, \
                 disable_gradient_checkpointing(model, trainer.args.gradient_checkpointing_kwargs):
                completions = self.sample(model, ids, temperature=trainer.temperature)
        finally:
            trainer.model.train(was_training)
        return dict(prompt_ids=ids, completion_ids=completions, logprobs=None,
                    generated_token_ids=completions)


# Keep the optional RL dependency out of the production inference module.
from trl import GRPOTrainer


class AgentGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, schema_policy, **kwargs):
        self.schema_policy = schema_policy
        super().__init__(*args, rollout_func=schema_policy.rollout, **kwargs)

    def _get_per_token_logps_and_entropies(
        self, model, input_ids, attention_mask, logits_to_keep, batch_size=None,
        compute_entropy=False, **multimodal,
    ):
        require(all(value is None for value in multimodal.values()), "Text-only decision trainer")
        batch_size = batch_size or input_ids.size(0)
        logps, entropies = [], []
        for start in range(0, input_ids.size(0), batch_size):
            ids = input_ids[start:start+batch_size]
            attention = attention_mask[start:start+batch_size]
            kwargs = dict(input_ids=ids, attention_mask=attention, use_cache=False)
            if "logits_to_keep" in self.model_kwarg_keys:
                kwargs["logits_to_keep"] = logits_to_keep + 1
            logits = model(**kwargs).logits[:, :-1, :][:, -logits_to_keep:, :]
            supports = []
            for row, row_mask in zip(ids, attention, strict=True):
                prompt = row[:-logits_to_keep][row_mask[:-logits_to_keep].bool()].tolist()
                supports.append(self.schema_policy.support(
                    prompt, row[-logits_to_keep:].tolist(), logits.size(-1)))
            allowed = torch.as_tensor(np.stack(supports), device=logits.device)
            values, entropy = constrained_logps(
                logits, ids[:, -logits_to_keep:], allowed, self.temperature, compute_entropy)
            logps.append(values)
            if compute_entropy:
                entropies.append(entropy)
        return torch.cat(logps), torch.cat(entropies) if compute_entropy else None
