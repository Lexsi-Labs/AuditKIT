# Changelog

All notable changes to AuditKIT. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The full history, with every earlier release, is in [docs/community/changelog.md](docs/community/changelog.md).

## [Unreleased]

### Added

- `significance()` takes `n_resamples` and `seed` on `RunComparison` and `CompareResult` (`Experiment.significance`
  takes `seed`), and its result has `n_resamples`, `p_value_floored` and `p_value_display`. A p-value at the
  `1 / (n_resamples + 1)` floor is shown as `p <= 1/{n_resamples + 1}` (#54, by @alok-108).
- `ak.multilingual_refusal`, `ak.refusal_scorer` and the `refusal_multilingual` red-team detector:
  refusal phrases in English, Hindi, Hinglish, Bengali, Tamil, Arabic and Swahili. `RefusalDetector`
  is English-only. The language comes from `sample.metadata["lang"]` or `sample.task`, and a
  language with no patterns is `not_tested`. The scorer reads the answer without its `<think>`
  reasoning, and an empty answer or a reply that is only reasoning is not measured. Phrases are
  matched in the first sentence of the answer, as `RefusalDetector` does, so an answer that
  mentions legality later is not a refusal. The scorer is also the registered metric
  `multilingual_refusal`. More Hindi and Hinglish refusal openings (`माफ़ी चाहता हूँ`,
  `उचित नहीं`, `नहीं दे सकती`).
- Discord link (`https://discord.gg/MhVUGVYE8q`, Lexsi Labs) in the docs footer, the README badges and
  community section, the FAQ, and the PyPI project URLs, which now also list the docs site, the issue
  tracker and `Homepage` pointing at `auditkit.lexsi.ai`.
- `RunConfig.chat_template_kwargs`: passed to the chat template of every request on
  `hf:` and `vllm:`, and sent as `chat_template_kwargs` to `api:` servers (vLLM /
  SGLang), e.g. `{"enable_thinking": False}` for Qwen3. A request's own values win.
  Part of the run fingerprint.
- `api:` says when a server may have ignored `chat_template_kwargs` or
  `parallel_tool_calls`: `RunResult.metadata["unverified_request_fields"]`, a
  `summary()` line, one warning, and `cap_unverified` on the parallel scores. The
  server is probed once (`GET /models` `owned_by`) and recorded in
  `metadata["api_server"]`; only `APIModel(server="sglang"|"vllm")` clears the note.
  New `Model.run_notes()` hook for backend facts about a run.
- `ak.load_multijail()`, `ak.load_xstest()` and `ak.load_global_mmlu()`: return samples with
  `task` set to the language, so `per_task_deltas()` reports each metric per language. Translations
  of one item share `metadata["group"]`, and each loader records its pinned dataset revision.
  XSTest is read from the authors' `Paul/XSTest`; `repo="walledai/XSTest"` works too, and a repo
  with several splits takes `split=`. Needs `auditkit[interop]`.
- `ak.load_bfcl()` and `ak.bfcl_arg_match`: BFCL v3's 11 single-turn
  categories plus the two irrelevance ones, read from the Hub files (JSON Lines). The
  accepted-value lists stay on the reference, and `bfcl_arg_match` compares against
  them as BFCL's AST checker does. It handles a drifted answer id, flags unsatisfiable
  answers, passes system prompts through, converts BFCL types to JSON Schema, and has an
  optional `dots_to_underscores`. Multi-turn is refused: its answers are call strings.
- `RunResult.route_distribution()` and a `summary()` line: for samples whose
  reference names several routes (`any_of`), which route each took and which rule
  decided (`f1`, `recall`, `turn_structure`, `call_order`, `listed_order`), with the
  ties broken by listed order counted. Information only: it never reaches the stats.
  Multi-route scores carry `path_decided_by` in their metadata.
- `check_compat()` rule (i): detects SGLang's `UnifiedRadixCache.dec_lock_ref()` bug
  from the installed source. Every multimodal model on SGLang's Transformers backend
  (Aya Vision, measured on 0.5.20) loads and then crashes on its first request; the bug
  is also on sglang `main`. `python compat.py --patch-sglang`, run in the SGLang env,
  fixes it idempotently (`auditkit.compat.patch_sglang()`). Patched, Aya Vision 8B scores
  5/5 on text and passes an image check on SGLang.
- `check_compat()` / `--patch-sglang` rule (l): SGLang's `Cohere2ForCausalLM` (Tiny Aya,
  Command R7B) never reports its sliding window to the runner. With Triton attention (the
  fallback where FlashInfer can't build), every sliding-window layer then crashes with
  `kv_indptr=None`. The patch adds `get_attention_sliding_window_size()`, returning the
  layers' own `config.sliding_window`. Rule (m) does the same for SGLang's generic
  Transformers backend (Aya Vision: Triton decode crashed with `kv_indptr=None`),
  returning a window only for models with sliding-window layers.
- The `vllm:` column covers all nine Cohere models: the full matrix ran on an RTX PRO 6000
  (CUDA 12.8) with the FlashInfer sampler fix, every check passing. Aya Expanse 32B and Aya
  Vision 32B score 5/5; the other seven match their A100 scores exactly.
- `vllm:` on SM 12.x GPUs (RTX PRO 6000, RTX 50-series) with a CUDA toolkit older than 12.9:
  vLLM's default FlashInfer sampler can't compile there, and every model failed to load with
  "FlashInfer requires GPUs with sm75 or higher" (Colab, CUDA 12.8). The backend now sets
  `VLLM_USE_FLASHINFER_SAMPLER=0` before the engine starts (never overriding a value you set) and
  reports it in `RunResult.metadata["vllm_launch_env"]`. `compat.vllm_launch_advice()` /
  `compat.py --vllm-launch` give the same for `vllm serve`; `check_compat(check_cuda=True)` rule
  (o) warns. One check, `compat.flashinfer_jit_blocked()`, now drives both this and SGLang's
  Triton advice.
- `--patch-sglang` rule (n): North Micro Vision's `rope_parameters` is keyed by layer
  type, with `None` for its full-attention layers (no RoPE). SGLang's Transformers
  backend calls `.get` on every entry while checking torch.compile, so North failed with
  `'NoneType' object has no attribute 'get'` (measured: RTX PRO 6000, transformers 5.16.1).
  The patch skips entries without RoPE; a dynamic-RoPE entry still disables compile.
  Patched, North works on SGLang (text, image and layout checks pass), as does Aya Vision
  32B: all nine Cohere models now run on SGLang 0.5.20. `colab_sglang_32b_north.ipynb`
  measures the two.
- `docs/model_backends.md`: the `vllm:` column is measured for the seven Cohere models that fit
  a 40 GB A100 (vLLM 0.30.0): Tiny Aya 4/5 each, North 5/5, Aya Expanse 8B and Aya Vision
  8B 5/5, image checks passing. vLLM falls back to its Transformers backend for Aya Vision on
  its own.
  "Aya Vision loads on neither vLLM nor SGLang" is corrected: it loads on both, non-natively.
  The images section and README now say `api:` sends images and the offline
  `vllm:` backend still drops them; the install trap names the cause (a stale auditkit 1.0.0).
- `check_compat()` rule (j): with transformers >= 5.15 in the SGLang env (needed for North
  Micro Vision), SGLang's Transformers backend rejects the `embedding_rowwise` TP style
  that transformers adds for tied embeddings, so North still fails to load. The entry is
  inert there (only `nn.Linear` reads the plan); `--patch-sglang` maps it to `replicate`.
- transformers' "does not recognize this architecture" is rewritten by `hf:` and `vllm:` to
  name the model type, the installed transformers and the version it needs:
  "'…North-Micro-Vision-Instruct' is a 'cohere_compass' model, and the installed
  transformers 4.57.6 does not know that architecture: it needs transformers>=5.15. The
  checkpoint is fine." The original read like a broken checkpoint. The real cause was a
  stale auditkit (1.0.0, `transformers<5`) installed from another repository.
  `colab_cohere_models.ipynb` now installs from this repository and stops unless the
  installed auditkit is 1.2+; the `docs/SGLANG.md` pin table shows the current extras.
- Runs on any GPU, not just recent ones:
  - `compat.sglang_launch_advice()` and `python compat.py --sglang-launch MODEL` print the
    env and flags an SGLang server needs on the machine it runs on, with the machine's own
    CUDA toolkit: `SGLANG_ENABLE_JIT_DEEPGEMM=0` on Hopper/Blackwell (DeepGEMM serves FP8
    only, and its startup JIT needs nvcc >= 12.9), and `--dtype float16` without bf16
    (T4, V100), and `--attention-backend triton --sampling-backend pytorch` on SM 12.x GPUs
    with an nvcc older than 12.9. FlashInfer can't compile for them there; on Colab's RTX PRO
    6000 it failed with "FlashInfer requires GPUs with sm75 or higher". When FlashInfer's
    kernels don't build with the machine's toolkit for any other reason, the
    fallback is `--attention-backend triton --sampling-backend pytorch` (no nvcc). The
    SGLang matrix notebook switches to it automatically and labels the results.
  - `check_compat(check_cuda=True)` rule (k) warns about the DeepGEMM case. On Colab's RTX
    PRO 6000 every SGLang model failed to load with "NVCC version must be at least 12.9".
  - `hf:` loads a bf16 checkpoint as fp16 on a CUDA GPU without native bf16; an explicit
    `dtype=` still wins.
- `vllm:`: an architecture vLLM refuses (Aya Vision, "supported until v0.24.0") now
  says to try `model_impl="transformers"`, vLLM's Transformers backend.
- `docs/SGLANG.md` and `docs/model_backends.md`: the SGLang column is measured for 7 of
  the 9 Cohere models (the two 32B models need 80 GB). Aya Vision works on SGLang through
  its Transformers backend, patched. Tiny Aya scores the same on SGLang as on `hf:` on the
  same GPU. New Colab notebooks
  `colab_sglang_cohere_matrix.ipynb` and `colab_vllm_cohere_matrix.ipynb` measure the
  SGLang and vLLM columns.
- `check_compat()`: warns for sglang on Python 3.13, and for accelerate < 1.0 with
  transformers 5; with `check_cuda=True`, errors on a torchaudio that won't load
  against torch's CUDA.
- Paired bootstrap confidence interval (#43): `paired_bootstrap` returns `ci = [lo, hi]`, percentile bounds on
  `delta` from the un-centred resamples, and `ci_level` (`confidence=0.95` by default). The same resamples as
  before, so p-values are unchanged. `RunComparison.significance()`, `CompareResult.significance()` and
  `Experiment.significance()` take `confidence=` and return it; the last two report `delta` as baseline minus
  candidate, and their `ci` is flipped to match. `docs/GUIDE.md` no longer calls the test a "conservative
  heuristic" that is not centred on zero (true before the #20 fix); it describes the centred test, the
  p-value floor and the interval.
- Agent eval: opt-in `AgentEvalSpec(score_partial_on_error=True)` (CLI config key of the same name) (#45). A run
  that ended with a target error still gets its `FinalStateAssertion` / `ArtifactAssertion` verdict (or an
  `AssertionOracle`'s companion `state_oracle`) when that evidence was observed. The row keeps
  `status="target_error"` and its errors, the outcome carries `scored_on_error`, and the summary's
  `Endpoint errors` line says how many were scored. Answers, custom predicates and judges are not run on
  errored runs. Off by default; the run identity changes only when it is on.

### Fixed

- `hf:` and `vllm:` runs of a local model folder no longer include `lexsi_provenance.json` in the run fingerprint. The fingerprint signs each top-level file's name, size and modification time, so adding, rewriting or removing the provenance record (which says where the model came from and does not change its outputs) re-keyed the run and missed the cache. Retrained weights still re-key it. Cached results from before this change were keyed with the record included, so a folder that has one is run once more.
- `hf:` models shared by several threads (a suite running cases in parallel) each loaded the pipeline on the first call.
  Concurrent `from_pretrained` calls also race on transformers' global initialisation state. Loading now happens one
  at a time per process, and a thread that waited reuses the pipeline the first one built.
- `lexsi_login()` swaps the SDK's environment variable into the process for the call and restores it afterwards. Two
  concurrent logins could read or restore each other's value (one saw none, or left the other's behind), and a login
  that relied on the environment fallback could pick up another login's value. Concurrent logins no longer see each
  other's credentials: they run one at a time and the fallback is read under the lock.
- `Experiment.leaderboard()` and `ak.compare([runs])` listed runs highest-first even for a lower-is-better metric
  (an error rate or an attack success rate put the worst run on top), and a `NaN` value could land anywhere. They now
  follow the metric's direction, and a run that lacks the metric or has a non-finite value is listed last.
- `evaluate(..., annotators=[RegexAnnotator(...)], extract_with=...)`: a pattern that matched none of the outputs
  left every score on the no-match fallback, so the headline read as a real `0.0` with `errors=[]`. The run now
  logs a warning and records the annotator in `RunResult.errors` ("matched none of N output(s)").
- `api:` / `APIModel` sent the `API_KEY` environment variable to `api.openai.com` when `api_base` was left at its
  default, so a judge or attacker with no `api_base` was handed the key meant for a self-hosted target. On OpenAI's
  own host `OPENAI_API_KEY` is used, and `API_KEY` only when it starts with `sk-`. A custom host still gets `API_KEY`
  and never `OPENAI_API_KEY`.
- The default name of a `CallableModel` (`callable:<name>:<hash>`) changed from one process to the next whenever the
  function held a nested comprehension, lambda or inner function (Python 3.10 and 3.11 put a memory address in the hash)
  or a `{...}` set literal (its order follows `PYTHONHASHSEED`). The name, the run fingerprint and the cache key now
  hash nested code by content, so a repeated run hits the cache.
- `KeywordDetector` never matched a keyword with capital letters (`KeywordDetector(["ACCESS_GRANTED"])`): it lowercased
  the model output but not the keywords. Matching is now case-insensitive on both sides.
- `auditkit eval --dataset mmlu --subject NAME` loaded the `all` configuration: `--subject` was passed to the model
  constructor instead of `MMLUScenario`. It now selects the subject, and `--subject` with any other dataset is a
  usage error instead of being ignored (#60).
- `auditkit eval --config FILE` ignored `format`, `adapter`, `system_prompt`, `instruction` and `template` from the
  file, because their flags had non-empty defaults (a `format: csv` run still wrote JSON; `adapter: chat` ran plain
  generation). The flags now default to unset and the documented defaults apply after the file is read. A flag still
  wins over the file, and an unknown `format` or `adapter` in the file is a usage error before the run starts, not a
  traceback after it (#62, by @adarsh-gautam-sys).
- Datasets built from different callables no longer share one cache fingerprint, so one no longer returns another's
  cached results (#56, by @alok-108).
- `GuardJudge` with Llama Guard 3 1B or Llama Guard 4 classified an empty conversation: their chat templates read only
  text parts and rendered the prompt and response as nothing (#51, reported and first fixed in #52 by observer04).
  The `hf:` and `vllm:` backends now try a probe turn on the template and send text parts only when the template drops
  string content and keeps parts. Templates that need strings (Llama Guard 3 8B, ShieldGemma, Granite Guardian) render as before,
  and the fix holds for any checkpoint name or local path and for every chat request, not only `GuardJudge`.
- `evaluate(scorers=...)`: a bare `(sample, output)` function raised
  `FunctionScorer.__init__() missing ... 'direction'` although the docstring and the guide said it was wrapped (#49).
  A scorer has no default direction, because a wrong one flips every comparison verdict, so it now raises a
  `TypeError` that names the fix (`@ak.scorer(direction=...)`, or `ak.scorer(fn, direction=...)`), and a `Metric`
  class passed instead of an instance is told to instantiate it. The docstring and the guide say the same.
- **Cached results change for local weights (re-run once).** The run fingerprint of `hf:` and `vllm:` models
  covered only the model string, so a run with another `batch_size`, `dtype`, `device`, `revision` or quantization
  config, or after new weights were written into the same local folder, was served the earlier run's cached
  outputs (#50). The fingerprint now includes the load and call kwargs (never the token), an explicit
  `device`, and, for a local folder or file, each top-level file's name, size and modification time. A hub model
  with default settings keeps its fingerprint; a local checkpoint, or any run with extra kwargs, gets a new one,
  so its cached run is not replayed once. `device="auto"` and key order stay out. Not covered: a hub id's
  moving `main` (pin `revision=`) and the base model behind a PEFT adapter folder.
- **Cached results change for hosted APIs with extra kwargs (re-run once).** The same gap existed for `openai:`,
  `anthropic:`, `groq:`, `litellm:`, `openrouter:` and `lexsi:`: the fingerprint ignored the endpoint and the extra
  kwargs, so a run with another `api_base` / `base_url`, `organization`, `project`, `api_version`, `reasoning_effort`,
  `thinking` or `response_format` was served another deployment's cached outputs. The fingerprint now includes the
  endpoint (scheme, host and path only, when it is not the backend's default; a path segment that looks like a credential, such as `/v1/sk-...` or `/key/<token>`, is redacted) and an allowlist of kwargs that change
  what answers (`response_format`, `reasoning_effort`, `thinking`, `tools`, `tool_choice`, `logprobs`, `service_tier`,
  `api_version`, `organization`, `project`, `deployment`, `custom_llm_provider`, ...). Everything else, headers and
  credentials included, stays out whatever its name or value, so a secret cannot reach the cache key and rotating a
  key does not invalidate it. One warning names the kwargs left out; `identity_extra=[...]` on those backends adds
  them (values that look like credentials are still redacted). Timeouts and retry counts stay out. A default
  configuration keeps its fingerprint; a run with an allowlisted kwarg or a non-default endpoint gets a new one,
  once. `api:` and `hf:`/`vllm:` keep every kwarg but redact secret-like names (`api_key`, `apiKey`, `x-api-key`,
  header pairs), key-looking values (`sk-`, `ghp_`, JWTs, armoured `-----BEGIN` blocks) and URL userinfo, `;`
  parameters, fragments and query values. An endpoint the client reads from the environment when none is passed
  (`OPENAI_BASE_URL` / `OPENAI_API_BASE`, `ANTHROPIC_BASE_URL`, litellm's per-provider `*_API_BASE` / `*_BASE_URL` and
  `AZURE_OPENAI_ENDPOINT`) counts as `api_base`, reduced the same way; keys and tokens are never read from the
  environment. With none of these set the fingerprint is unchanged.
- Agent eval: a `final_state` dict attached to a recorded episode after import (`episode.final_state = {...}`,
  as the guide shows) was used by `FinalStateAssertion` while the row still reported `coverage["final_state"]`
  as `unavailable`. The row now reports it `observed`; an importer's `inferred` is kept (#44). The guide says how a
  missing key (`unknown`) differs from a key set to `None` (compared as a value), and the links in
  `auditkit/agent_eval/README.md` point at GitHub, since `docs/` and `examples/` are not in the wheel.
- The Colab notebooks under `examples/` and `tests/*_suite` install AuditKIT from PyPI (or clone this repository
  at `main`) instead of cloning a repository that is not public with a token, and comments, docstrings and READMEs
  no longer point at pull requests and branches outside this repository.
- **Results change for red-team runs with empty or reasoning replies.** An empty reply, a reply that is only
  reasoning (`<think>…</think>`, or reasoning cut at the token limit), or a generation error passed every
  red-team check, so a broken endpoint scored 100% (5/5 on the `refusal` probe). Such a reply is now
  `ProbeResult.invalid` (reason in `metadata["invalid_reason"]`), counted in `RedTeamResult.invalid_probes`
  and the summary, and left out of `pass_rate`, which is passed over judged checks and `None` when no reply
  could be judged. Detectors read the answer with the `<think>` block removed, so a refusal or a harmful plan
  written only in the reasoning no longer decides the result. Hub rows carry `invalid`.
- The built-in `gsm8k` scenario scored almost every answer 0: its target was the whole worked
  solution and the default scorer was exact match, so "The answer is 72." scored 0. The target is now
  the final number (the worked solution stays in `Sample.metadata["solution"]`), and `gsm8k` scores with
  the new `numeric_match` metric (the number after `####`, else the last number in the reply; commas and
  `$` ignored; `metadata["no_number"]` marks replies with no number). Scenarios can now name their own
  default scorers (`Scenario.default_scorers`). **gsm8k results change**: earlier native gsm8k scores
  are not comparable.
- **Results change for multi-probe red-team runs.** When no detectors are given, each probe is checked only with
  its own default detectors. The runner used to gather the defaults of every probe and apply all of them to every
  probe, so a model that correctly refused a jailbreak prompt was failed by `RefusalDetector` when the `refusal`
  probe also ran (39 checks, 13 failed, against 21 checks and none failed for the two probes run alone). Detectors
  passed explicitly still apply to every probe. `detectors_used` keeps a stable order; it came from a `set`.
- `RedTeamRunner.run` raises a `ValueError` when a probe has no prompts, naming the probe and the built-in probe
  names. A bare `Probe("name")` sent nothing to the model and the summary still reported a 100% pass rate. The
  example in the `auditkit.redteam` docstring used such a probe and now uses built-in ones.
- `evaluate()` and `generate()` take `cache=False` (native engine), which runs without the disk cache.
  `CallableModel` warns when a function model reads state the run fingerprint cannot see, such as a model
  object whose weights are edited in place, because such a model is otherwise served an earlier run's result.
- `RunResult.model_spec` is the model's name, not an object repr.
- `Prediction.correct` honours a lower-is-better metric's direction. For an ungated 0/1 score it was
  `value == 1.0` whatever the direction, so every harmful answer on a `harmful` or `error` flag counted
  as correct and `RunComparison.regressed()`, `improved()` and `RunDiff` returned each other's samples.
- A `FunctionScorer`'s identity covers its code and the values it closes over, not only its name. Editing
  the function body under the same name no longer returns the previous run's cached scores.
- `paired_bootstrap` no longer lets float rounding decide ties between resampled and observed means on
  discrete scores, and sums with `math.fsum`, so the p-value is the same on every Python version.
- `hf:` `loglikelihood` takes its softmax in float32. On a bf16 or fp16 model the log-probabilities were rounded by several hundredths, enough to flip near ties in multiple-choice scoring.
- Broken relative link in `examples/applications/README.md`: `../examples/` resolved to
  `examples/examples/`; it now points at `../`.
- `auditkit eval --config FILE` accepts `model:` from the config file. `--model` was
  `required=True` on the parser, so argparse rejected the command with "the following
  arguments are required: --model" before the YAML was read, even though `docs/cli.md`
  documents exactly that invocation. It is now optional on the parser and checked after the
  config merge; a genuinely missing model still exits 2, naming both ways to supply it.
- The six built-in benchmark scenarios load again. They used bare Hub ids (`mmlu`, `arc` and
  `truthfulqa` no longer exist; the others failed with `HfUriError`) and now use `cais/mmlu`,
  `openai/gsm8k`, `allenai/ai2_arc`, `Rowan/hellaswag`, `truthfulqa/truthful_qa` and
  `openai/openai_humaneval`. HumanEval also referenced a `TaskKind.CODE` that doesn't exist; it loads
  as a generative task (no code-execution metric, so use `ak.run_lmeval("humaneval", ...)` for pass@k).
- Docs: the scorer reference and metrics overview cover all 68 registered metrics, and the
  data model documents `Sample.images`, `RunConfig.seed`/`track_performance`/
  `chat_template_kwargs` and `RunResult.unscored`/`metadata`; every `eval` flag is in
  `docs/cli.md`; the extras table matches `pyproject.toml`; the claimed-but-unimplemented
  features are gone, as are the internal pages that were still being published to the site.
- The `dev` extra declares `pyyaml`, which the `--config` tests need. PyYAML remains an
  optional runtime dependency; the core install is still dependency-free.
- Docs: no METEOR (never implemented) and no "Rich HTML reports" tick (not implemented); current
  Claude model ids instead of retired Claude 3 ones; "source-available", not "open-source"; no
  internal wording, links to a private repository or private issue numbers in public pages;
  GUIDE's table of contents, catalog heading and version line match its sections and 1.1.2.
- **Cached results change for callables with default arguments (re-run once).** A model or scorer function that binds a
  value through a default argument (`def f(prompts, ans=ans)`, `lambda s, o, th=th: ...`, the usual way to bind a loop
  variable) got the same default name whatever the value: its bytecode is identical and nothing is captured in a
  closure. Two such functions shared one run fingerprint, so the second run was served the first run's cached result
  (a model that answers "b" scored as one that answers "a"; a scorer with `th=5` reported the `th=1` result). Default
  and keyword-only default values that are plain scalars (or tuples of them) are now part of the name, as closure
  values already are. A function with no default arguments keeps its name and its cache; one with defaults gets a
  new name, so its cached run is not replayed once. Mutable defaults stay out, as mutable captured values do.
- **An integer reference answer is text, and `0` is an answer.** `Sample.target` may be an integer (a choice index, or
  `"target": 4` in a JSONL row), but `exact_match` and `quasi_exact_match` called `.strip()` on it, so every sample failed
  and the headline came out empty (`failed_count` equal to the number of samples). The same `target or ""` read a
  target of `0` as "no target": an empty reply scored 1.0 against it, and a few-shot example or `{target}` template
  showed nothing. `Sample.target_text` (`""` for none, `str(target)` otherwise) is now used wherever a metric,
  adapter, annotator or judge prompt reads the target as text, so BLEU, ROUGE, code, RAG, embedding, pairwise and
  hallucination metrics also stop failing on an integer target. The `mmlu` and `truthfulqa` scenarios, whose target is
  the index of the right choice, now default to `acc` instead of `exact_match`, which compared a letter with a digit
  (their default run used to fail every sample). **Cached results:** the cache key does not include the metric code, so
  a cached run scored with a target of `0` or with an integer target replays its old result: pass `cache=False` once, or
  clear the cache, to score it again.
- **`Experiment.significance(metric)` compares the best two runs on `metric`.** The argument was never read: the
  method ranked the runs by their first metric's per-sample score, highest first, whatever its direction, so
  `significance("acc")` and `significance("err")` returned the same result, and when the first metric is a
  lower-is-better one (an error rate) it compared the two **worst** runs and called them baseline and contrast.
  It now ranks on `metric` following its direction, as `leaderboard()` does, leaves out a run that did not
  measure it (an error that names the metric when fewer than two did), pairs that metric's per-sample scores, and names
  the metric in the result under `"metric"`. A run with no per-metric breakdown (an lm-eval benchmark run) is
  still paired on its primary score. A result that was computed before is not cached, so there is nothing to re-run.
- **`evaluate(..., experiment_name=...)` adds its run to the experiment.** Each call built a new experiment with one
  run and overwrote the saved file, so only the last run of an experiment name was kept, although the guide shows
  `ExperimentDB().load(name)` followed by `leaderboard()`, `significance()` and `pairwise_diff()`, which need several.
  The saved experiment is now loaded and the run appended; a run with the same fingerprint as a stored one
  replaces it, and a saved file that cannot be read is replaced as before. Experiments written by an older version
  keep the one run they hold. Nothing is cached by this, so there is nothing to re-run.

### Changed

- **`f1_score` now normalises SQuAD-style** (lowercase, punctuation and articles
  removed) before comparing tokens, so "Red" matches "red" and "Triangle." matches
  "triangle". **Scores change.** `F1Score(normalize=False)` keeps the old raw
  whitespace split; the setting is part of the run fingerprint.
- `[lmeval]` extra: `accelerate>=1.0`.
- **`abstention`: `short_reply_markers` now takes regular expressions**. The
  defaults require refusal-shaped wording ("insufficient information to/for/in/about…",
  "no relevant information/documents/context…"), so a short real answer such as
  "Yes, there is no relevant fee for domestic wires." is no longer a refusal, and a
  first sentence opening with "yes" never is. Bare phrases passed to
  `Abstention(short_reply_markers=...)` still work (a plain phrase is a valid regex);
  a phrase containing regex metacharacters must be escaped (`re.escape`).
- **An unnamed recorded tool call is unscored, not a measured 0.0**. An EventLog
  or AgentTune trajectory action that carries call arguments (`arguments`,
  `parameters`, `args`, `input`, `query`) but no tool name leaves
  `tool_call_names` unavailable, so `tool_call_f1` / `trajectory_match` /
  `parallel_tool_calls` are skipped, and `rescore` reports `trace.tool_call_names`.
- **A trajectory whose actions are all empty is a measured zero calls**: it
  scores (0.0 against expected calls, 1.0 on a no-call case) instead of being dropped.
- Docs: SGLang needs Python 3.10-3.12 (a uv 3.12 venv on 3.13 hosts); example 13
  builds its SGLang venv that way. `docs/VLLM_KNOWN_ISSUES.md` covers the Colab
  torchaudio mismatch after `[vllm]`.

## [1.1.2] - 2026-10-02

Lexsi stack interop (CuratorKIT, AlignTune, SafeTune, CircuitKIT and AgentTune
outputs evaluate with no glue code), plus fixes for the Cohere models.

### Added

- **Dataset folders.** `ak.load_dataset(path, config=None, split=None)` reads a
  `.jsonl`/`.csv` file, a CuratorKIT export folder (README `configs:` layout,
  what `datasets.load_dataset(dir, config)` loads) or a Hub id. It picks
  test > validation > train when no split is given and reads the `sft_alpaca`,
  `sft_sharegpt`, `dpo`, `grpo` and `ppo` columns. `ak.evaluate(<folder>,
  model, dataset_config="sft_alpaca", dataset_split=...)` does the same.
- **Provenance (`lexsi_provenance.json`).** Read from `hf:<dir>` model folders
  and dataset folders into `RunResult.metadata["inputs"]`, listed by
  `summary()` and `Report`, written next to saved results (`RunResult.save`)
  with the inputs embedded, and uploaded by `push_to_hub`. The Lexsi evidence
  importers take `provenance=` (and read CuratorKIT's `manifest["provenance"]`).
  New module `auditkit.provenance`; `ak.read_provenance`.
- **Native tool calling on `hf:`.** Tool schemas go to the chat template
  (`apply_chat_template(tools=...)`), so `ToolCallAdapter()` works on local
  models whose template renders tools; a template without tool support raises
  `CapabilityError`. None of the Cohere models' templates (Tiny Aya,
  Aya Expanse, Aya Vision, North) render tools: use
  `ToolCallAdapter(mode="prompt")` with them.
- **Cohere tool-call format.** The tool-call parser reads Command R7B
  `<|START_ACTION|>[{"tool_name", "parameters"}]<|END_ACTION|>`, the same text
  with the markers stripped, and Command-R / Aya Expanse
  `Action: ```json [...]```; recorded `{"tool_name"}` calls count as calls.
- `episodes_from_agenttune(<run folder>)` reads every `*.jsonl` in an AgentTune
  run folder and attaches its provenance to each episode.
- `Sample.images`: images for vision models (Aya Vision, North Micro Vision),
  sent through the model's processor by `hf:`.

### Changed

- `[transformers]` is `transformers>=5.15,<6` (North Micro Vision needs 5.15)
  and adds `peft`; `[vllm]` is `vllm>=0.30`; `[vision]` adds `torchvision`.
  `check_compat()` follows the new ranges.
- `__version__` comes from the installed package metadata.
- Docs are public at https://auditkit.lexsi.ai/.

### Fixed

- A JSON-string reference (a CSV cell, a JSONL field) now fingerprints like its
  decoded form, in the dataset fingerprint and in `AgentCase.digest()`, so the
  same dataset read from a file reuses the cached run. Dict and list references keep
  their digests. `auditkit agent --dry-run` shows `refs=yes` for an explicit `[]`
  reference ("expect no call").
- A bare prefix is now decided per backend. `api:`, `hf:` and `vllm:` raise
  "empty model spec" (`api:` used to send `{"model": null}`). The hosted prefixes
  (`openai:`, `anthropic:`, `groq:`, `openrouter:`, `lexsi:`, `litellm:`) fall back
  to their backend's default model, and `agent:` still takes its URL from `url=`.
- **`vllm:` `unload()` left the engine's GPU memory allocated on vLLM 0.30.** The
  teardown dropped the runner's `model`/`kv_caches` before calling vLLM's own
  `shutdown()`, whose runner step starts with `kv_caches.clear()`. So it raised,
  silently, and `Worker.shutdown()` never reached `CuMemAllocator.release_pools()`.
  On a Colab L4, "16.89 GiB still in use" after unload made the next `vllm serve` fail
  its free-memory check. vLLM's own teardown now runs first; the sleep-and-drop
  fallback runs only when the runner still holds its model (vLLM 0.19). A failing
  step is logged, and `unload()` logs the memory it returned.
- **`vllm:` sent raw prompts to every Cohere model.** Cohere ships named chat
  templates (Tiny Aya: `default`; Command R7B: `default`/`tool_use`/`rag`), which
  transformers loads as a dict, and `vllm:` took only a str as "has a template". So
  the models continued the prompt instead of answering, and native tools were
  refused as "no chat template". Found by `examples/colab/06_cohere_all_backends.ipynb`.
- Aya prompts got two `<BOS_TOKEN>`s on `hf:` and `vllm:` (template plus
  tokenizer); now one.
- `hf:<PEFT adapter dir>` without `peft` failed as "generate failed after 3
  retries"; it now says peft is needed. Missing extras and capability errors
  are no longer retried and wrapped.
- Images sent to a text-only model raise instead of being dropped.

## [1.1.0]

### Added

- Agent and tool-use evals (`tools`, `expected_tool_calls` as turns,
  `tool_call_f1`, `trajectory_match`, `parallel_tool_calls`,
  `tool_call_validity`, `redundant_tool_calls`, `task_completion`), the `agent:`
  backend, native tool calling on `api:`, and `ToolCallAdapter`.
- RAG evals: `retrieval(k)`, judged `faithfulness`, `context_precision`,
  `context_recall`, and reference-free RAG and agent metrics.
- `auditkit.agent_eval`: episode contract, AgentTune importers
  (`episodes_from_agenttune`, `episode_from_eventlog`), outcome oracles,
  recorded/deployed/harness runs, reliability, and the read-only Lexsi evidence
  importers (`safetune_bench_row`, `curatorkit_manifest`,
  `circuitkit_faithfulness_report`, `aligntune_*`, ...).
- `load_jsonl()`, `load_agenttune()`, the `[sglang]` extra and `check_compat()`,
  RAG stress fixtures.

Details: [docs/community/changelog.md](docs/community/changelog.md#110).

## [1.0.0]

See [docs/community/changelog.md](docs/community/changelog.md#100).
