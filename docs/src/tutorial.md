# Tutorial

To run the package, first install julia ([here](https://julialang.org/downloads/)).
To create a local environment with the package `cd` into your work directory and 
launch julia, then install the package (and other useful packages to handle the
data):
```julia
using Pkg; Pkg.activate(".")
```
```julia
Pkg.Registry.add(RegistrySpec(url = "https://github.com/ArndtLab/JuliaRegistry.git"))
```
```julia
Pkg.add(["IBSpector","VariantCallFormat","CodecZlib"])
```
You can now load the installed packages:
```julia
using IBSpector, VariantCallFormat, CodecZlib
```

## Preparing input data
For example, suppose you have a filtered `.vcf` file, i.e. it contains only designated callable sites. Then, distances between heterozygous SNPs are obtained counting called homozygous positions between consecutive heterozygous sites, as follows:
```julia
function get_seg(filtered_vcf::String)
    reader = VCF.Reader(GzipDecompressorStream(open(filtered_vcf, "r")))
    seg = Int[]
    p = 0
    chr = 0
    segstart = 0
    for r in reader
        if chr != VCF.chrom(r)
            p = 1
            segstart = 0
            chr = VCF.chrom(r)
        else
            g1, g2 = VCF.genotype(r, 1, "GT")[[1,3]]
            if g1 != '.' && g2 != '.'
                p += 1
                if g1 != g2
                    d = p - segstart
                    @assert d > 0
                    push!(seg, d)
                    segstart = p
                end
            end
        end
    end
    if p > segstart
        push!(seg, p - segstart)
    end
    return seg
end

f = "/myproject/myfavouritespecies.vcf.gz"

seg = get_seg(f)
```
Now we have a vector of IBS segments `seg`.

## Fitting and comparing demographic models
The tool requires three inputs: a vector of IBS segments lengths, a mutation rate and 
a recombination rate (both per bp per generation). Additionally, we need to choose
a range of demographic models with epochs of piecewise constant effective size.

In the simplest use case we can just call
```julia
mu = 1e-8
rho = 1e-8
results = demoinfer(seg, 1:8, mu, rho)
```
and the 8 models will be saved in `results.fits`.
Then we can obtain the most probable model in the set with
```julia
best = compare_models(results.fits)
```

### More advanced options
First, the IBS spectrum is obtained as a histogram and the binning can be 
controlled by the function `adapt_histogram` and its keyword arguments
```julia
h = adapt_histogram(seg)
mu = 1e-8
rho = 1e-8
```
Then we set up the `FitOptions` object that contains several parameters for the optimization.
We stick with default values and only initialize with the three required inputs:
```julia
fop = FitOptions(sum(seg), length(seg), mu, rho)
```
And we fit 8 different models, with a number of epochs in the range 1 to 8:
```julia
results = demoinfer(h, 1:8, fop)
```
The fitted models can be accessed with `results.fits`.
This second approach can be more convenient for running the inference on many genomes, as distributing histograms is much cheaper than whole IBS segments vectors.

See [Diagnostics](@ref) to inspect the result and assess goodness of fit and optimization convergence.