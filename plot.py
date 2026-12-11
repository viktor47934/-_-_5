import json
from pathlib import Path

import plotly.graph_objects as go


# Project directory

ROOT = Path(__file__).resolve().parent


# Load benchmark results

with open(ROOT / "results.json", encoding="utf-8") as file:
    data = json.load(file)


nobr = {}
br = {}


# Extract successful measurements

for item in data["benchmarks"]:

    if item.get("error_occurred", False):
        continue

    if item.get("run_type") != "iteration":
        continue

    parts = item["name"].split("/")

    if len(parts) < 2:
        continue

    if not parts[1].isdigit():
        continue

    n = int(parts[1])

    # Convert time to milliseconds

    unit = item["time_unit"]

    factors = {
        "ns": 0.000001,
        "us": 0.001,
        "ms": 1.0,
        "s": 1000.0
    }

    time = item["real_time"] * factors[unit]

    if time <= 0:
        continue

    if parts[0] == "BM_GPU_NoBR":
        nobr[n] = time

    elif parts[0] == "BM_GPU_BR":
        br[n] = time


# Common vector sizes

sizes = sorted(set(nobr) & set(br))

if not sizes:
    raise RuntimeError("No valid benchmark results")


# Output directory

output = ROOT / "graphs"

output.mkdir(exist_ok=True)


# Complexity graph

def plot_complexity(values, title, filename, color):

    x = sorted(values)

    y = [values[n] for n in x]

    # Linear reference O(N)

    coefficient = y[-1] / x[-1]

    theoretical = [
        coefficient * n for n in x
    ]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x,
        y=y,
        mode="lines+markers",
        name="Экспериментальные данные",
        line=dict(color=color, width=3)
    ))

    fig.add_trace(go.Scatter(
        x=x,
        y=theoretical,
        mode="lines",
        name="Теоретическая зависимость O(N)",
        line=dict(
            color="gray",
            dash="dash",
            width=2
        )
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Количество элементов N",
        yaxis_title="Время выполнения, мс",
        xaxis_type="log",
        yaxis_type="log",
        template="plotly_white",
        width=1100,
        height=650
    )

    fig.write_html(output / filename)


# Graph 1: NoBR complexity

plot_complexity(
    nobr,
    "Реальная вычислительная сложность NoBR",
    "complexity_nobr.html",
    "#2563eb"
)


# Graph 2: BR complexity

plot_complexity(
    br,
    "Реальная вычислительная сложность BR",
    "complexity_br.html",
    "#dc2626"
)


# Graph 3: Speedup

speedup = [
    nobr[n] / br[n] for n in sizes
]

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=sizes,
    y=speedup,
    mode="lines+markers",
    name="Ускорение BR относительно NoBR",
    line=dict(
        color="#16a34a",
        width=3
    )
))

fig.add_hline(
    y=1,
    line_dash="dash",
    line_color="gray",
    annotation_text="S = 1"
)

fig.update_layout(
    title="Ускорение алгоритма BR относительно NoBR",
    xaxis_title="Количество элементов N",
    yaxis_title="Коэффициент ускорения",
    xaxis_type="log",
    template="plotly_white",
    width=1100,
    height=650
)

fig.write_html(output / "speedup.html")


# Print experiment summary

max_index = speedup.index(max(speedup))

print("Graphs successfully created")
print(f"NoBR measurements: {len(nobr)}")
print(f"BR measurements: {len(br)}")
print(f"Common sizes: {len(sizes)}")
print(f"Maximum vector size: {max(sizes)}")
print(f"Maximum speedup: {max(speedup):.4f}")
print(f"At N = {sizes[max_index]}")
print(f"Output directory: {output}")