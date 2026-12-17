---
title: "LLM Text Synthesizer (Moved to the initial-methods Branch)"
type: docs
weight: 657
sidebar:
  exclude: true
prev: docs/petsard-yaml/synthesizer-yaml/sdv-methods
next: docs/petsard-yaml/synthesizer-yaml/dp-synthesizers
---

This page used to describe the parameters of the LLM text synthesizer (`class_name: LLM_synthesizer`). Privacy guarantee limitation: the synthetic output of the LLM text synthesizer does not carry a differential privacy guarantee covering the whole flow; its differentially private mechanism covers only the nearest-neighbor vote, while its prompts contain records of the training data. The LLM text synthesizer has moved to the [initial-methods branch](https://github.com/moda-gov-tw/PETsARD/tree/initial-methods) (tag `initial-methods-v1`) and is kept only for research comparison and for reproducing results produced with it. The original page is in that branch: [llm-synthesizer.md](https://github.com/moda-gov-tw/PETsARD/blob/initial-methods/doc_site/content/docs/petsard-yaml/synthesizer-yaml/llm-synthesizer.md).

{{< callout type="warning" >}}
Do not use the LLM text synthesizer (`class_name: LLM_synthesizer`) for synthetic data that needs a differential privacy guarantee.
{{< /callout >}}

Use the differentially private synthesizers instead:

1. The DP LLM text synthesizer dp-llm-synth: `method: custom_method`, `module_path: petsard/synthesizer/DP_LLM_synthesizer.py`, `class_name: DP_LLM_synthesizer`. See [Differentially Private Synthesizers]({{< ref "/docs/petsard-yaml/synthesizer-yaml/dp-synthesizers" >}}).
2. With `module_path: petsard/synthesizer/LLM_synthesizer.py`, this version stops with an error message that names the replacement.
