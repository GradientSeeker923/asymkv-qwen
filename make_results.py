import pandas as pd

data = [
    ["Qwen2.5", "baseline", "8k", 19200, 19200, "0%", "-", "-"],
    ["Qwen2.5", "asymkv", "8k", 19200, 13056, "32%", "-", "-"],
    ["Qwen3.5", "baseline", "8k", "6000+", "6000+", "0%", "-", "-"],
    ["Qwen3.5", "asymkv", "8k", "6000+", 3200, "45%-50%", "-", "-"],
]

columns = [
    "model", "method", "context", "kv_before",
    "kv_after", "reduction", "memory_peak", "latency"
]

df = pd.DataFrame(data, columns=columns)
df.to_excel("results.xlsx", index=False)

print("results.xlsx generated successfully.")