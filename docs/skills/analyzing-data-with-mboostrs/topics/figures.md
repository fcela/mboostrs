# Figures that build the reader's understanding

A figure earns its place by answering one question the reader has at that
point in the text. Write the question first, then choose the figure.

## Two kinds of figure

**Diagrams explain how something works.** Use one where the reader needs a
picture of the process to interpret the numbers:

| Idea | Diagram |
|---|---|
| who is in the analysis | boxes from the source to the final rows, with the count and reason at each exclusion |
| how the data are nested | people in clinics in regions; visits in people |
| what "holding age equal" compares | two groups split into age bands, compared within each band, then averaged |
| why a gap can mislead | arrows between the factor, the outcome and what affects both |
| how a number was built | the raw readings of one person, turned step by step into the value analysed |
| what happens when | a timeline of exposure, measurement and outcome |

Three to seven boxes are enough. Use the reader's words in them, and put the
real counts or one real example inside.

**Charts show the data.** In order of usefulness for a reader:

1. the distribution of the outcome, with every cutoff the text uses;
2. the outcome against each main factor in the raw data, with the points or
   the spread visible;
3. the raw and the adjusted result side by side, so the reader sees what the
   adjustment did;
4. the result under each reasonable alternative choice;
5. a summary of the findings, once the reader knows where they came from.

A report that has only the last kind asks to be believed.

## Build each figure to be read once

- The title states what the figure shows, in a sentence. The subtitle says
  what is plotted, for whom, and in which unit.
- Label lines and bars directly. Mark reference values ("130: cutoff") on the
  chart. Print the number of rows behind each point or bar.
- One quantity per axis. Never put "per extra unit" and "yes against no" on
  the same axis without converting them ("comparing-factors").
- Show ranges, and say in the caption what they are. Grey for "not
  distinguishable from zero" needs a legend.
- Start bars at zero. For points and lines choose limits that show the
  variation, and keep the same limits across panels that will be compared.
- Use one color for one meaning throughout the report, distinguishable in
  greyscale and to color-blind readers.
- Use counts for concrete people where possible: "19 of every 100" as a grid
  of 100 dots is easier to picture than 0.19.

## Place it in the text

Before the figure, ask its question. After it, walk through one mark: "The
third point is people aged 40 to 49. Their average is 122, and half of them
lie between 113 and 130." Then say what to notice, and what someone could
wrongly conclude from it.

## A flow of rows

```python requires=matplotlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

steps = [("Everyone in the file", 5200, None),
         ("Adults", 4100, "1,100 under 18"),
         ("Measured at the visit", 3700, "400 not measured"),
         ("Analysed", 3650, "50 pregnant")]
fig, ax = plt.subplots(figsize=(7, 4.6))
for k, (label, rows, removed) in enumerate(steps):
    y = -1.5 * k
    ax.text(0, y, f"{label}\n{rows:,} people", ha="center", va="center", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#eaf1f8", edgecolor="#1f5f99"))
    if removed is not None:
        ax.annotate("", (0, y + 0.45), (0, y + 1.05), arrowprops=dict(arrowstyle="->"))
        ax.text(0.9, y + 0.75, f"left out: {removed}", va="center", fontsize=10, color="#555555")
ax.set_xlim(-1.5, 3)
ax.set_ylim(-1.5 * len(steps) + 0.8, 0.7)
ax.axis("off")
# fig.savefig("rows.png", dpi=160, bbox_inches="tight")
assert all(a[1] >= b[1] for a, b in zip(steps, steps[1:]))
plt.close(fig)
```

## Look at every figure

Open the saved image at the size the reader will see. Check for cut-off or
overlapping labels, a legend that covers data, an axis nobody can read, and a
title the data do not support. Ask what a hurried reader would take from it
in five seconds. If that is wrong, change the figure.
