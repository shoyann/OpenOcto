# Requested scope and subsequent decisions

The original development request is retained locally outside the published
repository. This document records the decisions that define the released scope.

## User-authorized execution channel change

After the physical system, interface, evaluator and API adapter were built, live
API verification required a key and expense authorization. The user replied:

> 不用API用你调度也行吧

The user then specified:

> 你可以让个无上下文的GPT6 astra去操作啊

Accordingly, the demonstrated model-control channel is an isolated GPT-6 Astra
Codex subagent, started with `fork_turns="none"`, operating through a public
visual command bridge. It does not invoke a separately paid API. Model decisions
are actual image selections, not scripted classification or simulator truth.

The same physical environment, normalized image grounding, conventional control,
Inspect Robots action budgeting and independent scorer remain in force. The
operator is assigned the same ten seeds, 1000–1009. Its evaluation report is
explicitly **external assistant evaluation**, separate from the original
Responses API benchmark. Original API acceptance is not represented as passed.

The operator has no inherited parent conversation, debugging answers, code or
evaluation results. It retains its own new context across the ten episodes;
that experimental condition is disclosed when comparing results. The exact
model/context launch and allowed inputs are recorded in the evidence. This is
conversation/information isolation, not an OS sandbox restricting Codex tools.

## Backend decision

The actual host is WSL2 Ubuntu 26.04 with approximately 15 GiB allocated RAM and
12 GiB VRAM. The user explicitly authorized MuJoCo as fallback when Isaac Sim is
unsuitable. Documented NVIDIA memory requirements exceed this allocation, so
real MuJoCo is selected. No sudo, driver changes, paid cloud resources, model
training or fake simulator were used.

## Results vocabulary

- **Engineering**: deterministic controller/image-selection tests. Never model
  autonomy or an API benchmark.
- **External assistant**: actual isolated Codex model decisions over real frames,
  with independent physics scoring for the unchanged LAB-001 task. No API calls.
- **Benchmark**: the original fixed-task Responses API protocol, still requiring
  credentials, expense authorization and live verification.
- **Sandbox**: edited instructions with no independent task predicate; exploratory.

The verified execution report states measured outcomes separately. Missing data
are unknown or unverified, not fabricated.
