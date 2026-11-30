import pandas as pd
import matplotlib.pyplot as plt
import math

df = pd.read_csv("judge_results.csv")
n = len(df)
df_to_analyse = df[["correct", "grounded"]]

dic = {}
dic["retrieval_problem"] = len(df[(df["correct"] == 0) & (df["grounded"] == 1)]) / n
dic["good_rag"] = len(df[(df["correct"] == 2) & (df["grounded"] == 1)]) / n
dic["wrong_generation"] = len(df[(df["correct"] == 1) & (df["grounded"] == 1)]) / n
dic["parsing_error_llm_as_judge"] = (
    len(df[df["correct"].isna() & df["grounded"].isna()]) / n
)
dic["response_not_justified"] = (
    len(df[df["correct"].notna() & df["grounded"].isna()]) / n
)
dic["at_least_one_ref_not_supported"] = (
    len(df[df["correct"].notna() & (df["grounded"] == 0)]) / n
)
dic["correct_not_parsed"] = len(df[df["correct"].isna() & df["grounded"].notna()]) / n


assert math.isclose(sum(dic.values()), 1), " you  may forgotten at least  one case"

items = sorted(dic.items(), key=lambda x: x[1], reverse=True)
labels, values = zip(*items)
colors = plt.cm.tab10(range(len(labels)))

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(range(len(values)), values, color=colors, label=labels)
ax.bar_label(bars, labels=[f"{v:.1%}" for v in values])

ax.set_xticks([])
ax.set_ylabel("Proportion des questions")
ax.set_title("Répartition des cas du RAG")
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()
