# RASSM
RASSM is the code for our ASPLOS 2025 paper on residue-based adaptive tiling for SpMM and SDDMM. RASSM builds a small "residue" of the sparse matrix, one bitset of active rows and columns per 64 x 64 block, and uses it to pick row panels and 2D tiles whose dense-matrix footprints fit the cache. The tiled matrix keeps the non-zeros in CSR order, so the kernel stays simple. The repository also has the baselines we compared against: CSR, J-Stream, ASpT, CSF with uniform-shape and uniform-occupancy tiles, and Intel MKL.

### Citation
If you use RASSM in your work, please cite our paper:

Anirudh Jain, Pulkit Gupta, and Thomas M. Conte. 2025. RASSM: Residue-based Acceleration of Single Sparse Matrix Computation via Adaptive Tiling. In Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1 (ASPLOS '25), pages 907-923. https://doi.org/10.1145/3669940.3707219

```bibtex
@inproceedings{jain2025rassm,
  author    = {Jain, Anirudh and Gupta, Pulkit and Conte, Thomas M.},
  title     = {RASSM: Residue-based Acceleration of Single Sparse Matrix Computation via Adaptive Tiling},
  booktitle = {Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1},
  series    = {ASPLOS '25},
  year      = {2025},
  pages     = {907--923},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3669940.3707219}
}
```

GitHub also shows this citation through `CITATION.cff` ("Cite this repository").

### Download Instructions
Clone this repository using `git clone https://github.com/gt-tinker/RASSM.git`

### Pre-requisites
1. A C++17 compiler with OpenMP, such as gcc-13, Clang, or the Intel Classic Compiler ICC (preferred for reproducing the paper) -- https://www.intel.com/content/www/us/en/developer/articles/news/intel-c-compiler-classic-2021-2-1-release.html
2. cmake (version 3.13+)
3. boost, only the `program_options` library. Any recent version works, e.g. `sudo apt install libboost-program-options-dev` or `brew install boost`.
4. On macOS, OpenMP comes from Homebrew: `brew install libomp`.

Intel MKL is only needed for the `INTEL_MKL` baseline, which is built with ICC.

### Downloading the dataset
A script to download the dataset has been provided, `scripts/download_large_40M.sh`. The dataset requires around 45GB of space when uncompressed. The script will download all the matrices in our test suite and extract them in the format expected by the runscripts. The following steps can be used:
1. `export RASSM_DATASET=<desired download location>`
2. `export RASSM_HOME=<path to cloned repository>`
3. `bash $RASSM_HOME/scripts/download_large_40M.sh`

### Build Instructions

To build this repository, you will require a vectorizing C++ compiler that supports `c++-17`. We strongly suggest using the Intel Classic Compiler available from https://www.intel.com/content/www/us/en/developer/articles/news/intel-c-compiler-classic-2021-2-1-release.html for best reproducibility. GCC and Clang work as well.

#### Build steps:

1. `export RASSM_HOME=<path to cloned repository>` or `export RASSM_HOME=$PWD` if at the base level of the cloned repository
2. `cd $RASSM_HOME`
3. `mkdir build`
4. `export RASSM_BUILD=$RASSM_HOME/build`
5. `cd build`
6. `cmake ../code`
7. `make`

If everything goes smoothly, the `rassm` and `aspt` executables should be produced.

#### Suggestions
1. If you are using the suggested ICC compiler and building boost from source, you will need to run, `export BOOST_ROOT=<path to boost installation base>`, `export CC=icc`, and `export CXX=icpc` before running `cmake`.
2. With GCC or Clang the code is built for the host CPU (`-march=native`). To compare against the ICC build like for like, use `cmake ../code -DRASSM_ARCH=core-avx2`, which is what the ICC build uses.
3. On macOS, Apple's clang works with Homebrew's `libomp`. You can also use Homebrew's LLVM with `cmake ../code -DCMAKE_CXX_COMPILER=$(brew --prefix llvm)/bin/clang++`.

### Running the tests
From the build directory, run `make check`. This builds and runs four tests with `ctest`:
1. `reader_conformance` -- the Matrix Market reader on small files it has to read or reject.
2. `check_strict` -- the correctness checks catch a dropped non-zero, a sign flip and NaN, and pass correct results.
3. `golden_tiling` -- the tiling and the tiled matrix for synthetic matrices against the hashes in `code/tests/golden_tiling.txt`.
4. `kernel_check` -- every SpMM and SDDMM kernel against a reference implementation on small matrices and `data/test/FA.mtx`.

The tests take well under a minute. If you change the tiler on purpose, regenerate the hashes with `./golden_tiling --update $RASSM_HOME/code/tests/golden_tiling.txt` and check that only the entries you expected changed.

### Basic Testing
Once you have built the executable `rassm`, use the provided `$RASSM_HOME/scripts/run_basic_test.sh` script using `bash $RASSM_HOME/scripts/run_basic_test.sh`. This runs `rassm` itself and all the baselines (and `aspt` if it was built) for the SpMM and SDDMM kernels on `data/test/FA.mtx`, and checks every result against the reference. It ends with `all runs passed`.

### Reproducing Figure 6 from the paper
To reproduce Figure 6 from the associated paper, the following sequence of commands should be used, assuming you are in `$RASSM_HOME` and have set `RASSM_HOME`, `RASSM_BUILD` and `RASSM_DATASET` as above:
1. `bash scripts/run-all.sh` -- This runs RASSM and every baseline on the whole dataset with K = 256 (pass a different K as the first argument if you want one). It will require several hours to finish and we recommend not using the system during this time. One way to use this command and exit the shell instance is via `nohup`. The command will then be `nohup bash scripts/run-all.sh > run-all.log &`
2. `bash scripts/extract_stats.sh` -- This collects the median time and GFLOPS of every run into one csv file per scheme in `$RASSM_HOME/output`.
3. Open the Jupyter notebook `rassm_artifact_gen.ipynb` and hit the run button. Make sure the `working_dir` variable in the second block points to the output directory where the `extract_stats.sh` script generated the csv files. The notebook expects files from a 64-core run; if your machine has a different number of cores, set the `core` argument of `gen_df` and `get_file_names` to it.

The run scripts use one thread per physical core and the per-core L2 size as the cache budget, both read on Linux (`lscpu` and `/sys`), so run them on a Linux machine. Logs go to `$RASSM_HOME/logs`.

You should now be able to see the plots from Figure 6 of the paper. Recall that the exact numbers will vary on several factors such as the machine used, background processes, etc. However, the general trends should be similar.

This version fixes a number of bugs in the released artifact (see the commit history). With the configuration the run scripts use, RASSM's tiling is the same as before. Times are now converted with the measured frequency of the cycle counter instead of a fixed 2.6 GHz, so absolute times and GFLOPS on your machine are correct; the speedups between schemes do not depend on it.

### Command-line options
The full list of options is in `code/src/main.cpp`, and `rassm` prints it when it is given an option it does not know. The main ones are:
- `--mtx` (or `--m`) -- the Matrix Market (`.mtx`) file to run.
- `--type` -- the scheme to run: `RASSM` (default), `CSR_32`, `JSTREAM`, `CSF_US`, `CSF_UO` or `INTEL_MKL` (ICC builds only). ASpT is a separate executable, see below.
- `--kernel` -- `spmm` (default) or `sddmm`.
- `--feature` (`-f`) -- K, the number of columns of the dense matrices. `JSTREAM` SpMM needs a multiple of 32.
- `--threads` (`-t`) -- the number of OpenMP threads.
- `--numruns` (`-n`) -- the number of timed runs; the median is reported. `--layers` -- the number of copies of the dense matrices the runs cycle through.
- `--targCache` -- the cache budget in bytes that RASSM tiles for. The run scripts pass the per-core L2 size.
- `--cache-split` -- the share of the budget for the output (default 4), `--numways` -- the cache's associativity (default 8).
- `--Ri`, `--Rj` -- the residue block size (default 64 x 64, at most 512).
- `--oi-aware` -- grow row panels while their operational intensity does not drop (default 1).
- `--temporal-input`, `--temporal-output` -- size tiles by the temporal instead of the spatial footprint of the dense input and output (default 0).
- `--squeeze-tiles` -- merge small tiles in a panel (default 0).
- `--Ti`, `--Tj` -- the tile size for `CSF_US`; `--fixed-nnzs` -- the non-zeros per tile for `CSF_UO`.

The configuration used in the paper, as in `scripts/run-rassm.sh`:

`rassm --m <matrix.mtx> --feature 256 --threads <cores> --numruns 50 --layers 4 --Ri 64 --Rj 64 --targCache <L2 bytes> --greedy 1 --cache-split 4 --temporal-output 0 --temporal-input 0 --oi-aware 1 --kernel spmm`

ASpT takes positional arguments: `aspt <matrix.mtx> <K> <layers> <runs> <threads>`.

Every run first checks its result against a reference implementation and prints `Is correct? 1` (`ASpT Correct? 1` for ASpT), then prints the `Median Time` in seconds and the `GFLOPS`.

### Using RASSM as a baseline
If you want to compare against RASSM, please build it with ICC (or with GCC and `-DRASSM_ARCH=core-avx2` if ICC is not available) and run it with the configuration above, with `--targCache` set to the per-core L2 size of your machine and one thread per physical core. `scripts/run-rassm.sh` does all of this for a whole dataset. Report the `GFLOPS` line, which is computed from the median of the timed runs; `rassm` flushes the caches before every run. Run your method on the same machine with the same K and thread count. The other schemes in this repository can be run the same way with `--type`.

### Contact
Please don't hesitate to reach out to us if you have any issues using this code. You can open an issue on GitHub or email Anirudh Jain at anirudh.j@outlook.com.
