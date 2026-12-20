---
title: 快速入門
type: docs
weight: 100
prev: docs/
next: docs/installation
---

PETsARD 的目標客群為任何資料使用者，這代表我們不預期使用者需要具備工程知識，特別是 Python 程式能力。使用者僅需要使用以下三行 Python 程式碼，便可專注於設定檔的編寫：

```python
from petsard import Executor


exec = Executor(config=yaml_path)
exec.run()
```

我們唯一的公開類別只有 `Executor`，使用者透過 YAML 設定檔與 PETsARD 交流。所需的設定檔包括：

1. **PETsARD YAML**：一個合成執行對應一個設定檔
2. **Schema YAML**：一個資料表對應一個 Schema 設定
3. **Constraints YAML**（可選）：一個資料表對應一個約束條件設定

{{< callout type="info" >}}
**工作目錄**：指執行 Python 指令時，命令列（命令提示字元、PowerShell 或終端機）當下所在的資料夾，不一定是 PETsARD 的安裝位置。設定檔中資料檔案的相對路徑以工作目錄為基準，未另行指定路徑時，輸出檔案也儲存於工作目錄。例如於 `C:\petsard-demo` 執行 `python run.py` 時，工作目錄為 `C:\petsard-demo`，設定檔中的 `filepath: data.csv` 即為 `C:\petsard-demo\data.csv`。

以 `cd` 指令切換至指定資料夾，例如 `cd C:\petsard-demo`。確認目前的工作目錄時，Windows 命令提示字元輸入 `cd`，PowerShell、macOS 及 Linux 輸入 `pwd`。
{{< /callout >}}

## 什麼是 YAML？

YAML（YAML Ain't Markup Language）是一種人類可讀的資料序列化格式，PETsARD 使用它來進行實驗設定。

- **易讀易寫**：使用縮排和簡潔的語法，不需要程式設計背景也能理解
- **結構清晰**：透過縮排表達層級關係，視覺上一目了然
- **支援多種資料型別**：字串、數字、布林值、列表、物件等

以下情境可以幫助您選擇合適的 YAML 設定方式：

1. **[基本使用：以預設參數做資料合成](default-synthesis)**

  - 當您只需要基本的資料合成時
  - 用於簡單的隱私強化合成資料生成

2. **[基本使用與評測：以預設參數做資料合成與資料評測](default-synthesis-default-evaluation)**

  - 當您需要合成與完整評測時
  - 包含保護力、保真度與實用性評估

3. **[評測外部合成資料：以外部合成資料做預設評測](external-synthesis-default-evaluation)**

  - 當您想評估其他解決方案的合成資料時
  - 使用我們的評測指標來評估外部合成的資料

下列情境使用本版的擴充功能，請先依[擴充功能安裝](../installation/extended-features)完成環境設定：

4. **[半結構化資料：JSON讀取與輸出](../petsard-yaml/loader-yaml/json-format)**

  - 資料以JSON紀錄格式儲存時
  - 以Loader讀取JSON紀錄，可用[DP Copula或DP AdvGAN](../petsard-yaml/synthesizer-yaml/dp-synthesizers)合成，並以Reporter將合成資料與評測報告輸出為JSON

5. **[非結構化資料：文字合成與文字評測](../petsard-yaml/synthesizer-yaml/dp-synthesizers)**

  - 資料含自由文字(自然語言)欄位時
  - 以本機模型執行之DP LLM文字合成器合成自由文字；合成文字以[文字資料評測](../petsard-yaml/evaluator-yaml/text-evaluation)評估

6. **[缺失資料：以Median、KNN、MICE補償缺失資料](missing-compensation)**

  - 數值特徵欄位含缺失值時
  - 以公開或外部資料擬合補償策略，補償本地資料的缺失值

只要選擇符合您需求的情境，準備對應的 YAML 設定，即可執行上述程式碼。