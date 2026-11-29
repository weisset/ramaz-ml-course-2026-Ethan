# HW03 Writeup — Linear and Logistic Regression

Run `uv run python analysis.py` to generate your results, then answer the
questions below. Replace each `[your answer here]` with your actual response.

---

## Question 1 (3 pts): Learning Rate Effects

**Run `analysis.py`. It trains your linear regression model with three learning
rates: `lr=2e-5`, `lr=0.02`, and `lr=1.0`. Look at the `loss_curve.png` plot
and the printed loss values.**

**a)** Describe what the loss curve looks like for each learning rate.
What happens to the loss over the 200 epochs in each case?

For lr=2e-5, the loss curve is essentially nonexistent, the loss is nearly the same after 200 epochs. lr=0.02, on the other hand, has a very nice exponential curve that starts hitting an asymptopte by the end and reduces its loss all the way down to 0.298. With lr=1.0, the curve has a massive, near-immediate decrease in loss, but then the large learning rate causes the model to overshoot the minimum loss and the loss starts increasing again and by the end it has a worse loss than any of the other learning rates.

**b)** Which learning rate worked best within these 200 epochs? Describe what
the other runs suggest about steps that are too small or too large. Use
specific numbers from your printed output to support your answer.

The learning rate of 0.02 worked the best with a decrease in loss of 2.512.. The smallest learning rate, 2e-5, almost didn't change at all, its loss only decreased by 0.02 over the entire 200 epochs, suggesting that such a step size is too small to lead to any useful change. The learning rate of 1 demonstrated how too large of a step size will lead the model to overshoot the minimum loss, as the curve reached a minimum of 0.264, but ended with a massive loss of 19.8.

---

## Question 2 (3 pts): The Decision Boundary

**Look at your `decision_boundary.png` and the printed learned parameters
`w = [w1, w2]` and `b`.**

**a)** The decision boundary is the line where $\hat{y} = 0.5$, which means
$\sigma(x_1 w_1 + x_2 w_2 + b) = 0.5$.
Since $\sigma(z) = 0.5$ exactly when $z = 0$, the boundary satisfies:

$$x_1 w_1 + x_2 w_2 + b = 0$$

Using your actual trained values of $w_1$, $w_2$, and $b$, rewrite this as a
line equation in the form $x_2 = m x_1 + c$.
What are $m$ and $c$ in terms of $w_1$, $w_2$, and $b$?
If $w_2 = 0$, describe the boundary directly from the equation instead.

$x_{2} = 1.68300835655 x_{1} + 0.661838440111$
$c = \frac{-b}{w_{2}}$
$m = \frac{-w_{1}}{w_{2}}$

**b)** The plot shows the test points. How many of those points did the model
misclassify? Use the plot and the test accuracy to explain what you can conclude
about how well the model generalized to held-out examples.

Absolutely ZERO test points were misclassified by The Greatest Model That's Ever Lived. Basesd on the plot and test accuracy, this model generalized _very well_ to these held-out examples since it made no mistakes, and would likely do very well on even more examples.

---

## Question 3 (4 pts): One Gradient, Two Models

**Your base class `LinearModel` has a single `gradient` method, yet it correctly
trains both `LinearRegression` and `LogisticRegression`. That works because both
gradients reduce to the exact same formula:**

$$\frac{\partial L}{\partial \mathbf{w}} = \frac{1}{n} X^\top (\hat{\mathbf{y}} - \mathbf{y})$$

**a)** Linear regression uses `MSE = (1/2n) sum (yhat_i - y_i)^2`. Differentiate
the squared error term $(\hat{y}_i - y_i)^2$ with respect to $w_j$ and show how
the factor of 2 from the power rule cancels the $1/2$ in front, leaving the
formula above. Where would an extra factor of 2 appear if you had **not**
included the $1/2$?

take $\frac{\partial L}{\partial w_{j}}$ (power rule and chain)
$$
\frac{\partial L}{\partial w_{j}}=\frac{2}{2n} \sum_{i=1}^n(x_{i}^Tw+b-y_{i})x_{ij} = \frac{1}{n} \sum_{i=1}^n(x_{i}^Tw+b-y_{i})x_{ij}
$$
- we can compute function for derivative of any element j in w we can use that function for all terms of j
- and remember expanded of $x_{i}^Tw$ is $$x_i^T w = w_1 x_{i,1} + w_2 x_{i,2} + \dots + w_d x_{i,d} = \sum_{j=1}^{d} w_j x_{i,j}$$
So then $$\frac{\partial L}{\partial w}=\begin{bmatrix} \frac{\partial L}{\partial w_{1}} \\  \frac{\partial L}{\partial w_{2}} \\  \dots \\  \frac{\partial L}{\partial w_{d}} \end{bmatrix}$$

If I hadn't included that 1/2 then I would have $\frac{2}{n}$ as a fraction being multiplied with the sum.

**b)** Logistic regression uses binary cross-entropy with no $1/2$ factor, yet
its gradient is the *same* formula. Work through the BCE gradient yourself and explain in one or two sentences what
cancels in the BCE case so that no factor of 2 (and no leftover $\sigma'(z)$
term) survives.

$$\hat{y}_i = \sigma(z_i), \quad z_i = \sum_k w_k x_{ik} + b$$

$$\frac{\partial L}{\partial w_j} = \frac{1}{n}\sum_{i=1}^n \frac{\partial \ell_i}{\partial \hat{y}_i}\,\frac{\partial \hat{y}_i}{\partial z_i}\,\frac{\partial z_i}{\partial w_j}, \quad \ell_i = -\big[y_i\log\hat{y}_i + (1-y_i)\log(1-\hat{y}_i)\big]$$

$$\frac{\partial \ell_i}{\partial \hat{y}_i} = -\frac{y_i}{\hat{y}_i} + \frac{1-y_i}{1-\hat{y}_i} = \frac{\hat{y}_i - y_i}{\hat{y}_i(1-\hat{y}_i)}$$

$$\frac{\partial \hat{y}_i}{\partial z_i} = \sigma'(z_i) = \hat{y}_i(1-\hat{y}_i), \qquad \frac{\partial z_i}{\partial w_j} = x_{ij}$$

$$\frac{\partial \ell_i}{\partial z_i} = \frac{\hat{y}_i - y_i}{\hat{y}_i(1-\hat{y}_i)}\cdot\hat{y}_i(1-\hat{y}_i) = \hat{y}_i - y_i$$

$$\frac{\partial L}{\partial w_j} = \frac{1}{n}\sum_{i=1}^n (\hat{y}_i - y_i)\,x_{ij}$$

Since there's no square, a factor of 2 will never appear. There's no sigmoid derivative because this step $$\frac{\hat{y}_i - y_i}{\hat{y}_i(1-\hat{y}_i)}\cdot\hat{y}_i(1-\hat{y}_i) = \hat{y}_i - y_i$$ is us multiplying the sigmoid derivative $$\cdot\hat{y}_i(1-\hat{y}_i) $$ by its reciprocal, canceling it out.

---

## Question 4 (3 pts): The Number You Have To Beat

**Before it trains the Iris model, `analysis.py` finds the most common class
in the training labels. The baseline always predicts that class and evaluates
those predictions on the test split.**

**a)** Report the baseline and model accuracies on the **test** split.
What is their difference in percentage points, and which scored higher?

Training-majority baseline on test set: 40.0%
Test accuracy: 100.0% (0 errors in 20 examples)
Their difference is 60% and the model scored higher.

**b)** Why is a constant prediction a meaningful comparison? Consider another
dataset where class 0 is the training majority and accounts for 95 of the 100
test labels. If a model reported 94% test accuracy, what would you conclude
from comparing it with the baseline?

It's a meaningful comparison because it can give you a kind of bare minimum that your model should be able to beat, and if you can't get your model to perform better than it (like if it's 1% worse than the baseline as it is here), then maybe a model isn't useful here.
