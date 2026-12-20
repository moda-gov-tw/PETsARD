---
title: Getting Started
type: docs
weight: 100
prev: docs/
next: docs/installation
---


PETsARD's target audience is any data user, meaning we do not expect users to have engineering knowledge, particularly Python programming skills. Users only need to use the following three lines of Python code and can focus on writing configuration files:

```python
from petsard import Executor

exec = Executor(config=yaml_path)
exec.run()
```

Our only public class is `Executor`, and users interact with PETsARD through YAML configuration files. The required configuration files include:

1. **PETsARD YAML**: One synthesis execution corresponds to one configuration file
2. **Schema YAML**: One data table corresponds to one Schema configuration
3. **Constraints YAML** (optional): One data table corresponds to one constraint configuration

{{< callout type="info" >}}
**Working directory**: the folder the command line (Command Prompt, PowerShell or a terminal) is in when you run the Python command, which is not necessarily the folder where PETsARD is installed. Relative paths of data files in a configuration are resolved from the working directory, and output files are saved there unless another path is given. For example, if you run `python run.py` in `C:\petsard-demo`, the working directory is `C:\petsard-demo`, and `filepath: data.csv` in the configuration refers to `C:\petsard-demo\data.csv`.

Use `cd` to change to a folder, for example `cd C:\petsard-demo`. To show the current working directory, enter `cd` in the Windows Command Prompt, or `pwd` in PowerShell, macOS and Linux.
{{< /callout >}}

## What is YAML?

YAML (YAML Ain't Markup Language) is a human-readable data serialization format that PETsARD uses for experiment configuration.

- **Easy to read and write**: Uses indentation and concise syntax, understandable without programming background
- **Clear structure**: Expresses hierarchical relationships through indentation, visually clear at a glance
- **Supports multiple data types**: Strings, numbers, booleans, lists, objects, etc.

The following scenarios guide you in choosing the right YAML configuration:

1. **[Basic Usage: Data Synthesis with Default Parameters](default-synthesis)**

  - When you only need basic data synthesis
  - For simple privacy-enhanced synthetic data generation

2. **[Basic Usage with Evaluation: Data Synthesis and Evaluation with Default Parameters](default-synthesis-default-evaluation)**

  - When you need both synthesis and comprehensive evaluation
  - Includes protection, fidelity, and utility assessments

3. **[Evaluation of External Solutions: Evaluation of External Synthetic Data with Default Parameters](external-synthesis-default-evaluation)**

  - When you have pre-synthesized data
  - For evaluating existing privacy-enhanced solutions

The following scenarios use the extended features of this edition. Prepare the environment with [Extended Features Setup](../installation/extended-features) first:

4. **[Semi-structured Data: JSON Input and Output](../petsard-yaml/loader-yaml/json-format)**

  - When your data is stored as JSON records
  - Reads JSON records with the Loader, synthesizes data with a synthesizer such as [DP Copula or DP AdvGAN](../petsard-yaml/synthesizer-yaml/dp-synthesizers), and outputs the synthetic data and reports as JSON with the Reporter

5. **[Unstructured Data: Text Synthesis and Text Evaluation](../petsard-yaml/synthesizer-yaml/dp-synthesizers)**

  - When your data contains free-text (natural language) columns
  - Synthesizes free text with the DP LLM text synthesizer on a local model; the synthetic text is evaluated with [Text Data Evaluation](../petsard-yaml/evaluator-yaml/text-evaluation)

6. **[Missing Data: Missing-Data Compensation with Median, KNN and MICE](missing-compensation)**

  - When numeric feature columns contain missing values
  - Fits a compensation strategy on public or external data and fills the missing cells of the local data

Simply choose the scenario that matches your needs, prepare the corresponding YAML configuration, and run the code above.