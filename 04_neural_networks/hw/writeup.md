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
| baseline | 0.8134| 0.0192| 0.8233| 0.7745|
| dropout_schedule | 0.8227| 0.0045| 0.8310| 0.3096|

**a)** Look at `gen_gap` and at the loss curves in `ablation_curves.png`.

1. **Give numbers:** which configuration has the smaller `gen_gap`, and what are
   both means?
2. **Concept:** in one sentence, what does the gap between training loss and
   validation loss tell you about how a model will do on new data?
3. **Concept:** the `dropout_schedule` training loss is measured with dropout
   switched **on**, while validation loss is measured with it off. Does that make
   its gap look larger or smaller than its true generalization gap? Say why.

i. The dropout_schedule configuration has a smaller gen_gap (rounded mean ~0.310) than the baseline configuration's gen_gap (rounded mean ~0.775).
ii. The gap between training and validation loss can inform you about how close a model's performance on new data is to expectations.
iii. This would make the gap look larger than its true generalization gap, because during training, the dropout creates destructive noise to the MLP, so the training loss will usually be higher because you aren't actually training with the full MLP.

**b)** Look at `best_val_acc` (the validation accuracy of the restored
checkpoint).

1. **Give numbers:** which configuration has the higher mean `best_val_acc`, and
   what are both means? Is it the same configuration as in (a)?
2. **Concept:** explain why "smallest gap" and "highest accuracy" can pick
   different configurations, and describe a made-up configuration that would win
   on one and lose on the other.

i. dropout_schedule has a higher best_val_acc (rounded mean ~0.831) than baseline's (rounded mean ~0.822). It's the same config as in (a).
ii. A config with smallest gap doesn't mean that it's a good model, it just means that it behaves similarly to how it behaves on training data on real data, whereas the highest accuracy only cares about the real-data accuracy. So it's possible that config A will always guess 0 for example, so it's training loss vs real data loss (assuming the training data is diverse and representative) will be quite similar, but it would obviously have a very low accuracy. Whereas config B could be overfit to the training data, and then (assuming good diverse representative training data), config B will probably do alright on the real data, but the gap would be much larger since it would be the entirety of the validation loss (because training loss would be 0). So in this case config B's accuracy would likely be better than config A's, but config A would likely have a much smaller gap.

---

## Question 2: The Effect of Dropout (2 pts: 1 per part)

**a)** Use the **epochs 1-5 table** (training loss per epoch).

1. **Give numbers:** which configuration has the lower training loss in epochs
   1-5? Give both configurations' epoch-5 values.
2. **Concept:** why does dropout have that effect? Explain it in terms of what
   dropout does to the network on each training step.

i. In every epoch 1-5 the baseline config has a lower training loss (epoch-5 mean training loss 0.519) than dropout_schedule's (epoch-5 mean training loss 0.607).
ii. Dropout increases the training loss because every training step it's essentially deleting part of the network, meaning that this big, beautiful network that you've been building up through training is not being entirely utilized, only bits and pieces.

**b)** Use the summary rows `best_val_loss`, `final_val_loss`, `best_val_acc`,
and `final_val_acc`. Every run trained all 40 epochs, but `train` hands back the
checkpoint from the epoch with the lowest validation loss.

1. **Give numbers:** the mean of each of those four rows, for both configurations
   (eight numbers).
2. Which measure, loss or accuracy, shows more damage from training too long, and
   which configuration suffers more?
3. **Concept:** how can a model get worse in one of these measures while barely
   moving in the other?

i. baseline config: best_val_loss rounded mean ~0.520, final_val_loss rounded mean ~0.801, best_val_acc rounded mean ~0.822, final_val_acc rounded mean ~0.823. dropout_schedule config: best_val_loss rounded mean ~0.491, final_val_loss rounded mean ~0.506, best_val_acc rounded mean ~0.831, final_val_acc rounded mean ~0.831.
ii. Loss shows more damage from training too long, and the baseline configuration suffers more.
iii. Because loss measures how far off your predictions are, while accuracy is only measuring whether you were right or wrong, a loss could get worse from the model taking already incorrect predictions  that are just slightly off from the target and making guesses that are outrageously off from the target, but the accuracy doesn't change because the percentage of incorrect gueses remain the same (even if the guesses are more incorrect)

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

i. baseline gen_gap range rounded: min of ~0.749, max of ~0.802 (range 0.749-0.802). dropout_schedule gen_gap range rounded: min of ~0.298, max of ~0.319 (range 0.298-0.319).
ii. These ranges **definitely** do not overlap.
iii. This difference between config ranges seems to be real given the significance of said difference.

**b)** Apply the rule to the `test_acc` rows.

1. **Give numbers:** each configuration's range.
2. Do the two ranges overlap?
3. If they overlap: what would you have concluded from a single run (one seed,
   the way most people run it), and why would that conclusion have been
   unjustified? If they do **not** overlap in your run: say so, then answer
   items 1-3 again for the metric whose two ranges overlap the most.

i. baseline test_acc range rounded: min of ~0.805, max of ~0.824 (range 0.805-0.824). dropout_schedule test_acc range rounded: min of ~0.820, max of ~0.825 (range 0.820-0.825).
ii. The two ranges do overlap from 0.820-0.824.
iii. From a single run, I would have assumed that the baseline config's accuracy was worse than dropout_schedule's accuracy, but not I know it's at least able to be similar, and there's much less of a difference, since clearly it's possible for it to actually be the other way around.

---

## Question 4: Train Mode vs Eval Mode (2 pts: 1 per part)

This question is about a kind of bug that is a common source of silent failures
in PyTorch. It is about concepts: no table numbers are needed.

**a)** Suppose your `Dropout.forward` ignored `self.training` and always applied
the mask, including during validation.

1. What would happen to the predictions if you validated the same data twice?
2. What effect on accuracy would you usually expect?
3. Could one particular evaluation still give the same or higher accuracy? Why?

i. If you validated the same data twice, you'd get different predictions both times because dropout would randomly get rid of different pieces of the network on every forward pass instead of staying the same network being used both times.
ii. Usually, you'd expect lower accuracy, because you're basically deleting part of the network and not using the full, complete version you made.
iii. One particular run could still get the same or higher accuracy just because of luck, since the dropout could possibly get rid of harmful parts ofhte network or just leave it alone.

**b)** Consider an `MLP` built with `use_batchnorm=True` (not one of the
ablation configs, but your `MLP` supports it). Your `validate` calls
`model.eval()` itself, because the spec requires it. Suppose it did not, so the
model were still in training mode while validating.

1. What does batch norm compute its statistics from in training mode, and what
   does it use in eval mode?
2. Why does that change the numbers you would see?

i. In training mode, batch norm uses the mean and variance from the current batch, and updates its running stats using that batch. In eval mode, it uses the running mean and variance it learned during training.
ii. If you validate in training mode, each batch gets normalized based on the examples in it, so changing the batch size or order could change your numbers. It also updates the running stats using the validation data, so the validation metrics might not show how the model performs on new data.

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

i. I would increase the dropout rate from 0.3 to 0.4.
ii. The goal of this would be to reduce overfitting which would likely lead to the train loss to more accurately represent what the val loss would be (instead of being much less as it shows in the graph).
iii. The dropout_schedule still has a mean gen_gap of 0.3096 across the different seeds seeds (range of 0.2976–0.3186), so I think increasing dropout from 0.3 to 0.4 is a reasonable, and modest, change to make.

**Priority 2:**

i. I would just stop teh training earlier/have fewr epochs.
ii. THis is because the gen_gap only grows larger after around epoch ten, with no improvements to the val loss, so it's liekly we don't need all 40 epochs at least right now.
