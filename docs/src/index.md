```@meta
CurrentModule = IBSpector
```

# IBSpector

Documentation for [IBSpector](https://github.com/ArndtLab/IBSpector.jl).

Module to infer the history of effective population size, $N_e(t)$.
The history is assumed to be piece-wise constant.

## Data form of input and output

The genome needs to be SNP-called and the genomic distance between consecutive heterozygous positions needs to be computed. Heterozygous positions are the ones with genotype 0/1 or 1/0 (Note that the phase is not important). The input is then a vector containing such distances. Additionally, mutation and recombination rates need to be chosen and passed as input as well. See [Tutorial](@ref) for more details on preparing input data.

The demographic model underlying the inference is composed of a variable number of epochs and the population size is constant along each epoch. The duration of each epoch is also inferred.

The output is a vector of parameters in the form `[L, N3, T2, N2, T1, N1]` , in this case for three epochs. Pairs $(T_i, N_i)$ are the duration and size of each epoch, with $i$ growing from present to past, $L$ is the total sequence length. For $n$ epochs, $N_n$ is the ancestral population size in the furthermost epoch and extending to the infinite past. This format is referred to as `TN` vector throughout. The length `L` should match the input sequence length and is optimized to allow fitting only a subset of the spectrum.

```@index
```

```@autodocs
Modules = [IBSpector, IBSpector.Spectra]
```
