# BatchDraw Sampling - 23.12.26

BatchDraw sampling is a alternative sampling protocol for fast batched inference for multiple independent equilibrium sampler draws of a single system at once. This should be used for tasks requiring high throughput sampling of equilibrium structures of a single system where it can achieve speed ups fo around 6-7x the speed of the standard sampler at 200 ode steps.

**Included in this document**
- How to use BatchDraw sampling
- How BatchDraw works
- Guidance on tuning BatchDraw yourself
- Experiments and results used to formulate BatchDraw and set its default settings and expected speed up

## How to use the BatchDraw sampler


## How BatchDraw works


## Guidance on tuning BatchDraw yourself


## Experiments
Collaborating with Claude, two experiments were ran on a small set of 7 example protein systems to test the hypotheses of tree based sampling and reduced ode steps count respectively. 
1. **Tree width levels fitting**: How does tree width increase inference speed and what is the optimal tree width levels configuration producing output ensembles negligibly different to the base sampler? How does this vary across systems?
2. **Denoiser evaluation optimisation**: How much can the number of denoiser evaluations be reduced with negligible effect on output similarity to the base sampler, also as a function of tree widths and rho.

Experiment outcomes were assessed by a number of metrics evaluating similarity of the batch outputs to the standard edm sampler, specifically:

| Metric |  |
|---|---|
| RMSD | Mean pairwise $C_\alpha$ RMSD within a batch (ensemble diversity): ratio to the base sampler, and Pearson correlation across proteins |
| RMSF | Pearson correlation, RMSE (Å) and ratio to the base sampler |
| PCA | First two principal components of the $C_\alpha$-$C_\alpha$ distances, fitted to base sampler ensembles |
| $C_\alpha$-$C_\alpha$ distances | All residue pairs at least three apart in sequence, and the radius of gyration |
| Torsions | Backbone $\phi$, $\psi$ and side-chain $\chi_1$ angles |
| Structural validity | Number of side-chain clashes (atoms of different residues closer than 2 Å) and overlaps (any atoms closer than 1 Å) |
| Internal network energy | $-\log p(x)$ for each structure (defined below) |


**Ensemble similarity.** RMSD, PCA, $C_\alpha$-$C_\alpha$ distances, radius of gyration, torsions and energy are each scored with an energy distance between a batch $X$ and base sampler samples $Y$:

$$
\mathcal{E}(X, Y) = 2\mathbb{E}d(x, y) - \mathbb{E}d(x, x') - \mathbb{E}d(y, y')
$$

where $d$ is the distance between two structures for that metric. It is 0 when both follow the same distribution. We divided by $\mathbb{E}d(y, y')$ so that metrics and proteins are comparable.

**Score.** Two batches from the base sampler also differ by chance. We measure this noise $\eta_B$, the standard deviation of $\mathcal{E}$ for a base sampler batch of size $B$, and report $\text{score} = \mathcal{E} / \eta_B$. A score below 1 means the error is smaller than ordinary batch-to-batch variation, which is the tolerance we use. RMSF and structural validity are checked separately.

**Internal network energy.** The denoiser $D(x, \sigma)$ defines its own probability for a structure, up to a constant, through how well it recovered that structure from noise:

$$
-\log p(x) = \text{const} + \int \frac{\mathbb{E}_\epsilon \lVert x - D(x + \sigma \epsilon, \sigma) \rVert^2}{\sigma^2} d\ln\sigma
$$

We integrated over 16 noise levels between 1 and 1000 Å.

The goal of these experiments is to minimise the differences in these metrics to the base sampler to some tolerance whilst maximising the speed up. 

### Experiment 1: Tree width levels fitting
Keeping 200 ode steps and $\rho=7$ fixed, we changed only how many trajectories are running in parallel (tree width) at each noise level. Let $N$ be the number of steps, $B$ the batch size, and $\sigma_i$ the noise at step $i = 0 … N−1$. A width schedule is any $w_i$ that never decreases and reaches the batch size $B$ at step $F$, the first step at or below a chosen noise level (e.g. 20 Å). We trialled discretised (K-stage) versions of three functions: linear, quadratic and exponential, along with a grid of other non-decreasing widths.

#### Width schedules
We picked $K$ noise levels $\ell_1 > \ell_2 > \dots > \ell_K$, which split the steps into stages $k = 0 \dots K$. Stage $k$ covers the steps with $\ell_{k+1} < \sigma_i \le \ell_k$ (with $\ell_0 = \infty$ and $\ell_{K+1} = 0$) and runs $W_k$ trajectories. The width schedule is defines a step function:

$$
w_i = W_{k(i)}, \qquad k(i) = \lvert \lbrace j : \sigma_i \le \ell_j \rbrace \rvert, \qquad 1 \le W_0 \le W_1 \le \dots \le W_K = B
$$

The last stage always runs the full batch and starts at step $F$, so $\ell_K$ is the noise level that sets $F$. The three functions give the width of each stage, rounded to a whole number, from a starting width $W_0$:

| Shape | $W_k$ |
|---|---|
| Linear | $W_0 + (B - W_0)(k/K)$ |
| Quadratic | $W_0 + (B - W_0)(k/K)^2$ |
| Exponential | $W_0(B / W_0)^{k/K}$ |

We used $K = 5$ with levels at 100, 50, 20, 10 and 5 Å. Because stages are set by noise and not by step number, the same schedule can be used when $N$ and $\rho$ change in experiment 2.

![Step functions showing the number of parallel trajectories at each denoising step for the linear, quadratic and exponential shapes, and for exponential schedules with different starting widths](../assets/batchdraw-widths.png)

*Width schedules for a batch of 200. Left: the three shapes from $W_0 = 8$. Right: the exponential shape from different starting widths.*

#### Speed up
Each trajectory needs one denoiser evaluation per step. Compared with the base sampler, which needs $200B$ evaluations:

$$
\text{speed up} = \frac{200B}{\sum_i w_i} = \frac{200B}{\sum_k n_k W_k}
$$

where $n_k$ is the number of steps in stage $k$.

#### Error from sharing
Sharing steps does not change the distribution of any single sample. It only makes samples in the same batch more alike, which we call clumping. Two quantities determine it:

- $S_k$, the fraction of sample pairs that still share one trajectory during stage $k$. This depends only on the widths. If the $B$ samples divide evenly between $W_k$ trajectories,

$$
S_k = \frac{1/W_k - 1/B}{1 - 1/B}
$$

- $g_k$, how much closer two samples are than independent ones if their trajectories separate at level $\ell_k$, as a fraction of the mean distance between independent samples. This depends on the protein and the metric. $g = 0$ means that sharing down to that level had no effect.

A fraction $S_{k-1} - S_k$ of pairs separates at level $\ell_k$. With $g_0 = 0$ and $S_K = 0$, the expected energy distance caused by sharing is

$$
\mathcal{E}_\text{clump} = \sum_{k=1}^{K} (S_{k-1} - S_k) g_k = \sum_{k=0}^{K-1} S_k (g_{k+1} - g_k)
$$

In practice we counted the pairs exactly instead of assuming an even split.

#### Measuring every schedule from one run
$g_k$ does not depend on the widths, so it only has to be measured once per protein. We ran 16 batches of a "ladder" tree whose width roughly doubles at every level (6, 12, 25, 50, 100, 200), so each batch contains pairs that separated at each one. Every schedule with the same levels can then be scored from the formula above, without more sampling. We also ran the base sampler and the default tree directly (4 batches of 200 each) as a check.

#### Choosing the widths
For each batch size (50, 100 and 200) we take the fastest schedule whose score stays below 1 for every metric and protein:

$$
\max_{W_0 \dots W_{K-1}} \quad  \text{speed up}(W) \quad \text{such that} \quad \max_{\text{protein, metric}} \frac{\mathcal{E}_\text{clump}(W)}{\eta_B} < 1
$$

Once $g_k$ is known, scoring a schedule costs almost nothing, so we search all candidates (2,100 in total) and do not need an optimiser such as L-BFGS or Bayesian optimisation. The formula also shows what to expect: treating widths as continuous and minimising evaluations plus $\lambda$ times the clumping gives

$$
W_k \propto \sqrt{\frac{g_{k+1} - g_k}{n_k}}
$$

so the tree should stay narrow while sharing is harmless and widen where samples start to commit to their final structures.

#### Results
*To be added.*

### Experiment 2: Denoiser evaluation optimisation
