# HW04 Writeup — Neural Networks

Worth **10 points** (2 points per question), graded by the teacher.

## How to answer

1. Run `uv run python analysis.py`. It saves `ablation_curves.png` and
   `ablation_table.txt`.
2. Each lettered part (a, b) lists numbered items. Answer **every** item, in one
   or two sentences each, and label your answers (i), (ii), (iii) so the grader
   can find them.
3. Where an item says **give numbers**, copy them from your own table (three
   decimal places). Where it says **concept**, no numbers are needed.
4. Replace every answer placeholder (the line reading "your answer here" in square
   brackets) and fill in the empty cells of the Question 1 table. A part left as
   the placeholder scores 0.

## Reading your table

Both configurations were trained three times (three seeds). The table has two
sections:

- **Per-run table:** one row per run.
- **Summary table:** one row per metric per configuration, with columns `mean`,
  `spread` (`max - min`), `min`, and `max` across the three seeds. A metric's
  **range** is its `min` to `max`.

What the metric names mean:

| Name | Meaning |
|---|---|
| `final_*` | the value at the last epoch (epoch 40) |
| `best_*`, `test_acc` | the value at the epoch with the lowest validation loss (the checkpoint `train` restores) |
| `gen_gap` | `final_val` loss minus `final_train` loss |

The training loss starts high (about 2 in epoch 1, close to guessing among 10
classes) and falls quickly. That is expected, not a sign of a bug.

---

## Question 1: Reading the Table (2 pts: 1 for the table, 1 for parts a and b)

Fill in this table from the **summary** section of `ablation_table.txt` (read the
`mean` or `spread` column of the named row):

| Config | test_acc mean | test_acc spread | final_val_acc mean | gen_gap mean |
|---|---:|---:|---:|---:|
| baseline | | | | |
| dropout_schedule | | | | |

**a)** Look at `gen_gap` and at the loss curves in `ablation_curves.png`.

1. **Give numbers:** which configuration has the smaller `gen_gap`, and what are
   both means?
2. **Concept:** in one sentence, what does the gap between training loss and
   validation loss tell you about how a model will do on new data?
3. **Concept:** the `dropout_schedule` training loss is measured with dropout
   switched **on**, while validation loss is measured with it off. Does that make
   its gap look larger or smaller than its true generalization gap? Say why.

[your answer here]

**b)** Look at `best_val_acc` (the validation accuracy of the restored
checkpoint).

1. **Give numbers:** which configuration has the higher mean `best_val_acc`, and
   what are both means? Is it the same configuration as in (a)?
2. **Concept:** explain why "smallest gap" and "highest accuracy" can pick
   different configurations, and describe a made-up configuration that would win
   on one and lose on the other.

[your answer here]

---

## Question 2: The Effect of Dropout (2 pts: 1 per part)

**a)** Use the **epochs 1-5 table** (training loss per epoch).

1. **Give numbers:** which configuration has the lower training loss in epochs
   1-5? Give both configurations' epoch-5 values.
2. **Concept:** why does dropout have that effect? Explain it in terms of what
   dropout does to the network on each training step.

[your answer here]

**b)** Use the summary rows `best_val_loss`, `final_val_loss`, `best_val_acc`,
and `final_val_acc`. Every run trained all 40 epochs, but `train` hands back the
checkpoint from the epoch with the lowest validation loss.

1. **Give numbers:** the mean of each of those four rows, for both configurations
   (eight numbers).
2. Which measure, loss or accuracy, shows more damage from training too long, and
   which configuration suffers more?
3. **Concept:** how can a model get worse in one of these measures while barely
   moving in the other?

[your answer here]

---

## Question 3: Surviving Seed Noise (2 pts: 1 per part)

The three runs of one configuration differ only in their random seed, so any
difference among them is pure chance. A configuration's **range** across its
three seeds (`min` to `max` in the summary table) shows how far luck alone can
move a number.

**The rule:** a difference between the two configurations counts only if their
ranges **do not overlap**. (With only three seeds this is a rough guide, not a
proof.)

**a)** Apply the rule to the `gen_gap` rows.

1. **Give numbers:** each configuration's range (`min` to `max`).
2. Do the two ranges overlap?
3. Is the difference between the configurations real, or inside the noise?

[your answer here]

**b)** Apply the rule to the `test_acc` rows.

1. **Give numbers:** each configuration's range.
2. Do the two ranges overlap?
3. If they overlap: what would you have concluded from a single run (one seed,
   the way most people run it), and why would that conclusion have been
   unjustified? If they do **not** overlap in your run: say so, then answer
   items 1-3 again for the metric whose two ranges overlap the most.

[your answer here]

---

## Question 4: Train Mode vs Eval Mode (2 pts: 1 per part)

This question is about a kind of bug that is a common source of silent failures
in PyTorch. It is about concepts: no table numbers are needed.

**a)** Suppose your `Dropout.forward` ignored `self.training` and always applied
the mask, including during validation.

1. What would happen to the predictions if you validated the same data twice?
2. What effect on accuracy would you usually expect?
3. Could one particular evaluation still give the same or higher accuracy? Why?

[your answer here]

**b)** Consider an `MLP` built with `use_batchnorm=True` (not one of the
ablation configs, but your `MLP` supports it). Your `validate` calls
`model.eval()` itself, because the spec requires it. Suppose it did not, so the
model were still in training mode while validating.

1. What does batch norm compute its statistics from in training mode, and what
   does it use in eval mode?
2. Why does that change the numbers you would see?

[your answer here]

---

## Question 5: Design Reflection (2 pts: 1 per priority)

Even with dropout and the schedule, the `dropout_schedule` train/val gap does not
close completely (see its `gen_gap` in the table and its panel in
`ablation_curves.png`).

Name **two things you would try next** to shrink that gap, ranked in priority
order. For each priority:

1. **What you would change.** At least one of your two priorities must name a
   **concrete value** (for example a specific dropout rate, not "more dropout").
2. **Why,** in one sentence, tied to what your curves or table show.
3. For the priority with the concrete value: what in your own results (for
   example, how large the remaining gap is) makes that value a reasonable
   starting point?

**Priority 1:**

[your answer here]

**Priority 2:**

[your answer here]
