import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/trials.csv")
grouped = df.groupby("initial_size").moves.agg(["mean","std","count"])
grouped["mean"].plot(marker="o")
plt.fill_between(
    grouped.index,
    grouped["mean"] - grouped["std"],
    grouped["mean"] + grouped["std"],
    alpha=0.2
)
plt.xlabel("|L₀|")
plt.ylabel("Avg. moves to localize")
plt.show()
