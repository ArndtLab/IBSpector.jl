# Diagnostics

Let's say that we inferred some demographic models and we have 
obtained the most probable as explained in the [Tutorial](@ref) 
```julia
results = demoinfer(seg, 1:8, mu, rho)
best = compare_models(results.fits)
```
First we can print
```julia
results.fits
```
to see loglikelihood and log-evidence values.
We can also print
```julia
flags(best)
```
where the first flag indicates whether the maximum likelihood
optimization converged and other flags can help decide if
non convergence is true (see [`flags`](@ref)).
In case the non convergence is true, a more greedy search might
be needed (see [`FitOptions`](@ref)) and larger number of iterations
and/or optimization time allowed.

We can check z-score residuals, which are also stored in the results,
so they can be accessed directly
```julia
resid = results.resid[best.nepochs]
```
If we want to compute residuals with respect to a specific IBS spectrum,
rates or demographic history, we can recompute them
```julia
TN = [3e9, 1e4] # TN vector describing piece-wise constant demographic history
mu = 1e-8
rho = 1e-8
h = adapt_histogram(seg) # IBS spectrum
resid = IBSpector.compute_residuals(h, mu, rho, TN;
    naive=false
)
```
The function `compute_residuals` can take more optional arguments to refine
numerical integration that produces the expected IBS spectrum, however
it should not be needed to change those values.

Because the probabilistic model is Poisson, it might be that bins
in the tail have a skewed distribution of residuals, but the others
should closely follow a standard normal.
We can also assess the correlation structure of residuals
```julia
rs = sqrt.(h.edges[1][1:end-1] .* h.edges[1][2:end]) # bin midpoints
wth = IBSpector.mldsmcp(rs, h.edges[1], mu, rho, TN) # expected bin weights
resid, resid_hi, resid_lo, resid_hifam, resid_lofam = IBSpector.residstructure(h.weights, wth)
```
This function returns a tuple of vectors containing residuals and 95%
credible intervals for residuals, assuming a Poisson distribution with mean
equal to the expected value. Intervals are both at the single bin level
and family level for the whole histogram.