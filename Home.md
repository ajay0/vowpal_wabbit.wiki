# Overview
CBZO is a contextual bandit-style algorithm meant for multi-dimensional, continuous action space. It can learn different policies based on Zeroth-Order Optimization -- continuous optimization techniques which make use of gradient estimators that only require
values of the function to make an estimate. The variant of CBZO currently implemented in VW works in the 1-dimensional action space setting and can learn either constant or linear policies. The algorithm has optimal bounded regret when the cost function is smooth and convex.

# Setting and the Algorithm
Let the policy to be learnt by the algorithm, which maps contexts to actions be <img src="https://latex.codecogs.com/svg.latex?a_\bold{x}=p_\bold{x}(\bold{w})" title="a_\bold{x}=p_\bold{x}(\bold{w})" /> where <img src="https://latex.codecogs.com/svg.latex?\bold{x}" title="\bold{x}" /> is the context.

As mentioned earlier, the two variants of <img src="https://latex.codecogs.com/svg.latex?p" title="p" /> currently implemented are:

<img src="https://latex.codecogs.com/svg.latex?p_\bold{x}(\bold{w})=b" title="p_\bold{x}(\bold{w})=b" /> (constant policy)

<img src="https://latex.codecogs.com/png.latex?p_\bold{x}(\bold{w})=\bold{w_0}.\bold{x}&space;&plus;&space;b" title="p_\bold{x}(\bold{w})=\bold{w_0}.\bold{x} + b" /> (linear policy)

where <img src="https://latex.codecogs.com/svg.latex?\bold{w}&space;=&space;\{\bold{w_0},&space;b\}" title="\bold{w} = \{\bold{w_0}, b\}" />
<br/><br/>
Assuming <img src="https://latex.codecogs.com/svg.latex?c_\bold{x}(a_\bold{x})" title="c_\bold{x}(a_\bold{x})" /> to be the cost function, it is minimized as:

<img src="https://latex.codecogs.com/svg.latex?\bold{w}\leftarrow\bold{w}-\eta\;\nabla_\bold{w}c_\bold{x}(p_\bold{x}(\bold{w}))" title="\bold{w}\leftarrow\bold{w}-\eta\;\nabla_\bold{w}c_\bold{x}(p_\bold{x}(\bold{w}))" />\
<br/>
Using the [1-point gradient estimator](https://arxiv.org/pdf/cs/0408007.pdf) and chain rule, we arrive at:

<img src="https://latex.codecogs.com/svg.latex?\bold{w}\leftarrow\bold{w}-\eta\;c_\bold{x}(p_\bold{x}(\bold{w})&plus;\delta.u)\;\frac{u}{\delta}\;\nabla_\bold{w}p_\bold{x}(\bold{w})" title="\bold{w}\leftarrow\bold{w}-\eta\;c_\bold{x}(p_\bold{x}(\bold{w})+\delta.u)\;\frac{u}{\delta}\;\nabla_\bold{w}p_\bold{x}(\bold{w})" />

where <img src="https://latex.codecogs.com/svg.latex?u" title="u" /> is a uniform pmf over <img src="https://latex.codecogs.com/svg.latex?\inline&space;\large&space;\{-1,&space;1\}" title="\large \{-1, 1\}" />, and <img src="https://latex.codecogs.com/svg.latex?\inline&space;\large&space;\nabla_\bold{w}p_\bold{x}(\bold{w})" title="\large \nabla_\bold{w}p_\bold{x}(\bold{w})" /> can be computed precisely since <img src="https://latex.codecogs.com/svg.latex?\inline&space;\large&space;p" title="\large p" /> is known.

Importantly, by using the fact that <img src="https://latex.codecogs.com/svg.latex?\inline&space;\large&space;p" title="\large p" /> is known, we remove the dependence of sample complexity on <img src="https://latex.codecogs.com/gif.latex?dim(\bold{w})" title="dim(\bold{w})" />
 while suffering only <img src="https://latex.codecogs.com/svg.latex?||\bold{w}||_2" title="||\bold{w}||_2" /> dependence; the gap can be huge especially when <img src="https://latex.codecogs.com/svg.latex?dim(\bold{w})" title="dim(\bold{w})" /> is very large.
<br/><br/>
<img src="https://latex.codecogs.com/svg.latex?\inline&space;\large&space;p_\bold{x}(\bold{w})&plus;\delta.u" title="\large p_\bold{x}(\bold{w})+\delta.u" /> is the value loaded into the VW prediction to get back <img src="https://latex.codecogs.com/png.latex?\inline&space;\large&space;\large&space;c_\bold{x}(p_\bold{x}(\bold{w})&plus;\delta.u)" title="\large \large c_\bold{x}(p_\bold{x}(\bold{w})+\delta.u)" /> in the label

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
- `-l [arg]` - learning rate <img src="https://latex.codecogs.com/svg.latex?\inline&space;\large&space;\eta" title="\large \eta" />
- `--radius [arg]` - the radius of exploration <img src="https://latex.codecogs.com/svg.latex?\inline&space;\large&space;\delta" title="\large \delta" />. Defaults to `0.1`
- `--l1 [arg]` - l_1 lambda (L1 regularization)
- `--l2 [arg]` - l_2 lambda (L2 regularization)
- `--no_bias_regularization` - don't regularize bias

### Example Usage

```
vw -d [data_file] --cbzo --policy linear -l 0.0001 --radius 0.2
```