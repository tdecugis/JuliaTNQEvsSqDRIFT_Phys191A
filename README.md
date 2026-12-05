# Comparison of Tensor Network Quantum Eigensolver (TNQE) with SqDRIFT (Physics 191A Final Report, Fall 2026)

We compare the methods of TNQE and SqDRIFT for four molecules.
None of the simulation code used to implement TNQE or SqDRIFT are our own, but we ran tests varying several parameters in both methods for H6, H2O, H8, and N2.
We developed a comparison pipeline and made slight modifications to the TNQE code.


The original fork is the TNQE code from https://github.com/oskar-leimkuhler/TNQE-Julia/tree/main, from the method:

**Citation**: [Oskar Leimkuhler and K. Birgitta Whaley], *A quantum eigenvalue solver based on tensor networks*, ArXiv Preprint, 2024, DOI: [https://doi.org/10.48550/arXiv.2404.10223].

The IBM code is done using https://github.com/Qiskit/qiskit-fermions, from:

**Citation**: S. Piccinelli, A. Baiardi, S. Barison, M. Rossmannek, A. Carrera Vazquez, F. Tacchino, S. Mensa, E. Altamura, A. Alavi, M. Motta, J. Robledo-Moreno, W. Kirby, K. Sharma, A. Mezzacapo, and I. Tavernelli, "Quantum chemistry with provable convergence via randomized sample-based Krylov quantum diagonalization," arXiv:2508.02578 [quant-ph] (2025).


## Installation

To get started, first clone this repository and install the necessary Julia and Python dependencies below. 

Then you can run the calculations in "notebooks/demo_tnqe.ipynb".

## Dependencies

### Julia (TNQE)

Julia **1.10.x** is required: the package versions are pinned in `Project.toml` / `Manifest.toml`, which were
resolved with Julia 1.10 (newer Julia versions fail to resolve this manifest). Install everything with:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
```

| Package | Version | Used for |
|---|---|---|
| ITensors | 0.3.68 | MPS/MPO tensor networks, DMRG (the TNQE core) |
| HDF5 | 0.17 | reading the PySCF datasets, writing results |
| Optim, BlackBoxOptim, NLopt | 2.3, 0.6, 1.2 | Givens-angle and other optimisations |
| Combinatorics, Parameters, ConfParser | 1.1, 0.13, 0.1 | utilities, parameter structs, reading config files |
| Plots, GraphRecipes | 1.41, 0.5 | plotting in the notebooks |
| PyCall | 1.97 | calling PySCF from the notebooks |
| LinearAlgebra, SparseArrays, Random, Dates | standard library | |

### Python (SqDRIFT, HCI, datasets, figures)

Python 3 with:

```bash
pip install numpy scipy h5py matplotlib pyscf ffsim qiskit-fermions
```
## License
This project is licensed under the MIT License - see the LICENSE file for details.

## Citation
If you use this software in your research, please cite:

```
@misc{leimkuhler2024quantumeigenvaluesolverbased,
      title={A quantum eigenvalue solver based on tensor networks}, 
      author={Oskar Leimkuhler and K. Birgitta Whaley},
      year={2024},
      eprint={2404.10223},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
      url={https://arxiv.org/abs/2404.10223}, 
}
@misc{piccinelli2025sqdrift,
  title         = {Quantum chemistry with provable convergence via randomized sample-based Krylov quantum diagonalization},
  author        = {Piccinelli, Samuele and Baiardi, Alberto and Barison, Stefano and Rossmannek, Max and Carrera Vazquez, Almudena and Tacchino, Francesco and Mensa, Stefano and Altamura, Edoardo and Alavi, Ali and Motta, Mario and Robledo-Moreno, Javier and Kirby, William and Sharma, Kunal and Mezzacapo, Antonio and Tavernelli, Ivano},
  year          = {2025},
  eprint        = {2508.02578},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  url           = {https://arxiv.org/abs/2508.02578}
}
```
