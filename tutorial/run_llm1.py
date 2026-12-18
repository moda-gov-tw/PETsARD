# run_llm1.py -- text example: dp-llm-synth (DP_LLM_synthesizer), the same as run_dp3_llm.py
# 文字合成範例：以 dp-llm-synth(DP_LLM_synthesizer)執行，內容與 run_dp3_llm.py 相同
#
# Needs LM Studio serving openai/gpt-oss-20b on this computer / 需先在本機以 LM Studio 載入 openai/gpt-oss-20b 並開啟 Server
import runpy

runpy.run_path("run_dp3_llm.py", run_name="__main__")
