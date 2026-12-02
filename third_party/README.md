# STaR upstream integration

Source: https://github.com/ezelikman/STaR

Pinned commit: `6ffd3c4743da6c7a7369834c434359d9f7e0ac38`.
The 65 tracked upstream files are vendored, including `LICENSE.txt` (Apache-2.0)
and `CITATION.bib`. Upstream `.gitignore` is renamed `_upstream.gitignore` so
vendored configs/data remain visible to the parent repository. Exact upstream
file hashes are recorded in `star-source.json`.

`star-backend.patch` contains the entire source-code modification:

* Load the original GPT-J/JAX/TPU dependencies only when running the native CLI.
* Allow `eval_examples` to receive an existing tokenizer.

The body of the official blind/failure/rationalization loop is unchanged.
`agent_simulation/evaluation/star_official.py` imports that actual function; it
does not reimplement the scheduling loop. The adapter supplies `eval_batch`
using the existing Qwen model service and parses ecommerce JSON actions instead
of CQA option letters, arithmetic results or GSM answers. Exact JSON action
equality is task-specific, unlike upstream's case-insensitive text equality.
Context, role prompts, JSON schemas, citations and chat-format export are project
adaptations, not official STaR features. This integration uses existing task
instructions without adding the paper's benchmark few-shot demonstrations.

One blind output per case, then one hinted output only on failure;
`p_rationalization=1`, `p_show_hint_save=0`, temperature `0.01`, top-p `0.9`.
Batch size is one because upstream does not flush incomplete final batches.
Correct blind and rationalized outputs are combined for SFT, with answer hints
removed from student inputs. Unchanged Seller prices are included. No additional
prose/semantic scoring, DPO construction or action-only fallback is applied by
the official route. The existing task JSON schema is still enforced.

`iteration_train.py` remains byte-for-byte upstream and contains the native
generate → TFRecord → fine-tune → evaluate loop. It still requires the original
GPT-J/JAX/TPU backend and datasets. **The Qwen adapter currently connects the
generation/curation stage and exports to the existing training loader; it does
not port or execute that outer training loop.** This is an upstream-backed
ecommerce adapter, not an end-to-end reproduction of the paper's experiments.

From the project root, the existing CLI now defaults to the official engine:

```sh
./agent_simulation/python.sh -m experiments.star_curation prepare --output tmp/NEW_RELEASE
./agent_simulation/python.sh -m experiments.star_curation run --release tmp/NEW_RELEASE --output tmp/NEW_RUN --url SERVICE_URL --model MODEL_NAME
./agent_simulation/python.sh -m experiments.star_curation export --release tmp/NEW_RELEASE --records tmp/NEW_RUN/records.jsonl --output tmp/NEW_EXPORT
```

`customer-sft.jsonl` and `seller-sft.jsonl` contain the union of successful modes;
per-mode exports remain available for analysis. Runs record the official commit.
Old project-specific plans/checks are available only with `--engine project-legacy`.
Old saved generation records are not silently relabeled as official runs.

No model service is started and no training is launched by importing this code.
