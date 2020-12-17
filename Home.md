# Overview
CBZO is a contextual bandit-style algorithm meant for multi-dimensional, continuous action space. It can learn different policies based on Zeroth-Order Optimization -- continuous optimization techniques which make use of gradient estimators that only require
values of the function to make an estimate. The variant of CBZO currently implemented in VW works in the 1-dimensional action space setting and can learn either constant or linear policies. The algorithm has optimal bounded regret when the cost function is smooth and convex.

# Setting and the Algorithm
Let the policy to be learnt by the algorithm, which maps contexts to actions be <img src="https://latex.codecogs.com/svg.latex?a_%5Cbold%7Bx%7D%3Dp_%5Cbold%7Bx%7D%28%5Cbold%7Bw%7D%29" /> where <img src="https://latex.codecogs.com/svg.latex?%5Cbold%7Bx%7D" /> is the context.

As mentioned earlier, the two variants of <img src="https://latex.codecogs.com/svg.latex?p" /> currently implemented are:

<img src="https://latex.codecogs.com/svg.latex?p_%5Cbold%7Bx%7D%28%5Cbold%7Bw%7D%29%3Db" /> (constant policy)

<img src="https://latex.codecogs.com/svg.latex?p_%5Cbold%7Bx%7D%28%5Cbold%7Bw%7D%29%3D%5Cbold%7Bw_0%7D.%5Cbold%7Bx%7D%20&plus;%20b" /> (linear policy)

where <img src="https://latex.codecogs.com/svg.latex?%5Cbold%7Bw%7D%20%3D%20%5C%7B%5Cbold%7Bw_0%7D%2C%20b%5C%7D" />
<br/><br/>
Assuming <img src="https://latex.codecogs.com/svg.latex?c_%5Cbold%7Bx%7D%28a_%5Cbold%7Bx%7D%29" /> to be the cost function, it is minimized as:

<img src="https://latex.codecogs.com/svg.latex?%5Cbold%7Bw%7D%5Cleftarrow%5Cbold%7Bw%7D-%5Ceta%5C%3B%5Cnabla_%5Cbold%7Bw%7Dc_%5Cbold%7Bx%7D%28p_%5Cbold%7Bx%7D%28%5Cbold%7Bw%7D%29%29" />\
<br/>
Using the [1-point gradient estimator](https://arxiv.org/pdf/cs/0408007.pdf) and chain rule, we arrive at:

<img src="https://latex.codecogs.com/svg.latex?%5Cbold%7Bw%7D%5Cleftarrow%5Cbold%7Bw%7D-%5Ceta%5C%3Bc_%5Cbold%7Bx%7D%28p_%5Cbold%7Bx%7D%28%5Cbold%7Bw%7D%29&plus;%5Cdelta.u%29%5C%3B%5Cfrac%7Bu%7D%7B%5Cdelta%7D%5C%3B%5Cnabla_%5Cbold%7Bw%7Dp_%5Cbold%7Bx%7D%28%5Cbold%7Bw%7D%29" />

where <img src="https://latex.codecogs.com/svg.latex?u" /> is a uniform pmf over <img src="https://latex.codecogs.com/svg.latex?%5C%7B-1%2C%201%5C%7D" /> and <img src="https://latex.codecogs.com/svg.latex?%5Cnabla_%5Cbold%7Bw%7Dp_%5Cbold%7Bx%7D%28%5Cbold%7Bw%7D%29" /> can be computed precisely since <img src="https://latex.codecogs.com/svg.latex?p" /> is known.

Importantly, by using the fact that <img src="https://latex.codecogs.com/svg.latex?p" /> is known, we remove the dependence of sample complexity on <img src="https://latex.codecogs.com/svg.latex?dim%28%5Cbold%7Bw%7D%29" />
 while suffering only <img src="https://latex.codecogs.com/svg.latex?%7C%7C%5Cbold%7Bw%7D%7C%7C_2" /> dependence; the gap can be huge especially when <img src="https://latex.codecogs.com/svg.latex?dim%28%5Cbold%7Bw%7D%29" /> is very large.
<br/><br/>
A small interval around <img src="https://latex.codecogs.com/svg.latex?p_%5Cbold%7Bx%7D%28%5Cbold%7Bw%7D%29&plus;%5Cdelta.u" />, one for each value of <img src="https://latex.codecogs.com/svg.latex?u" />, are loaded into the VW prediction to get back <img src="https://latex.codecogs.com/svg.latex?c_%5Cbold%7Bx%7D%28p_%5Cbold%7Bx%7D%28%5Cbold%7Bw%7D%29&plus;%5Cdelta.u%29" /> in the label.

# Usage in VW

The `--cbzo` option enables usage of this algorithm. It is written as a new base learner and thus doesn't make use of other reductions in VW.

### Label Type

The label type is `VW::cb_continuous::continuous_label`, same as [the one `cats_pdf` uses](https://github.com/VowpalWabbit/vowpal_wabbit/wiki/CATS,-CATS-pdf-for-Continuous-Actions#label-type)

### Prediction Type

The prediction type is `VW::continuous_actions::probability_density_function`, same as [the one `cats_pdf` uses](https://github.com/VowpalWabbit/vowpal_wabbit/wiki/CATS,-CATS-pdf-for-Continuous-Actions#prediction-type)

### VW Text Format

Single-line format similar to CATS

### Options

- `--policy [arg]` - one of `constant`, `linear`. Defaults to `linear`
- `-l [arg]` - learning rate <img src="https://latex.codecogs.com/svg.latex?%5Ceta" />
- `--radius [arg]` - the radius of exploration <img src="https://latex.codecogs.com/svg.latex?%5Cdelta" />. Defaults to `0.1`
- `--l1 [arg]` - l_1 lambda (L1 regularization)
- `--l2 [arg]` - l_2 lambda (L2 regularization)
- `--no_bias_regularization` - don't regularize bias

### Example Usage

```
vw -d [data_file] --cbzo --policy linear -l 0.0001 --radius 0.2
```