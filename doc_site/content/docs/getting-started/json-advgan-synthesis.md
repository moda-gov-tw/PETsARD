---
title: "JSON Data and AdvGAN Synthesis (Moved to the initial-methods Branch)"
type: docs
weight: 140
sidebar:
  exclude: true
prev: docs/getting-started/external-synthesis-default-evaluation
next: docs/petsard-yaml/synthesizer-yaml/dp-synthesizers
---

This page used to describe the synthesis of JSON data with the AdvGAN synthesizer (`method: AdvGAN`). Privacy guarantee limitation: the synthetic output of the AdvGAN synthesizer does not carry a differential privacy guarantee covering the whole flow; its differentially private mechanism (DP-SGD) covers only the training of the discriminator. The AdvGAN synthesizer has moved to the [initial-methods branch](https://github.com/moda-gov-tw/PETsARD/tree/initial-methods) (tag `initial-methods-v1`) and is kept only for research comparison and for reproducing results produced with it. The original page is in that branch: [json-advgan-synthesis.md](https://github.com/moda-gov-tw/PETsARD/blob/initial-methods/doc_site/content/docs/getting-started/json-advgan-synthesis.md).

{{< callout type="warning" >}}
Do not use the AdvGAN synthesizer (`method: AdvGAN`) for synthetic data that needs a differential privacy guarantee.
{{< /callout >}}

Use the differentially private synthesizers instead:

1. Semi-structured JSON data: synthesize the table read from JSON with `method: DPflow_AdvGAN` (DP AdvGAN) or `method: DPflow_Copula`; the whole flow is differentially private. See [Differentially Private Synthesizers]({{< ref "/docs/petsard-yaml/synthesizer-yaml/dp-synthesizers" >}}).
2. Tutorial example: `tutorial/run_json1.py` synthesizes JSON data with DP AdvGAN; see `tutorial/README.md`.
