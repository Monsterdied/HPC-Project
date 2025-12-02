# Master Practical Course High-Performance Computing

This is the repository for the course:
Master Practical Course - Scientific Computing - High-Performance Computing (IN2106, IN4230)

## Table of Contents

- [Build](#build)
  - [Build Instructions](#build-instructions)
  - [Build Options](#build-options)
- [Testing](#testing)
- [Additional Requirements and Recommendations](#additional-requirements-and-recommendations)
  - [Assignment 1](#assignment-1)
  - [Assignment 2](#assignment-2)
  - [Assignment 3](#assignment-3)
  - [Assignment 4](#assignment-4)


## Build

### Build Instructions

The assignments are built using CMake.
Ensure that you have a working CMake installation and a `C++20` capable compiler.
Some assignments require specific hardware and software to be present on
your system, have a look at [subsequent section](#additional-requirements-and-recommendations) for details.

While you can use the classic Makefile-based generator, we recommend the usage of [ninja](https://en.wikipedia.org/wiki/Ninja_(build_system))
which focuses on build speed. You can install it by using your favourite package manager.
So, to build, just execute in the repository root:

```bash
mkdir build && cd build
cmake .. -G Ninja <build-options>   # alternatively use ccmake
cmake --build .
```

You'll find a descriptive overview of `<build-options>` in the [following-section](#build-options).
Each option needs to be prepended by a `-D`, e.g. `-DHPCLab_BUILD_ASSIGNMENT_1`.

### Build Options

| Option (`Default Value`)                     | Description                                                                                    |
|----------------------------------------------|------------------------------------------------------------------------------------------------|
| HPCLab_BUILD_ASSIGNMENT_(1\|2\|3\|4) (`OFF`) | Build assignment 1, 2, 3, or/ and 4                                                            |
| HPCLab_BUILD_TESTS (`OFF`)                   | Build the tests for enabled assignments                                                        |
| HPCLab_LOGGING_LEVEL (`INFO`)                | Sets global logging level. One of `TRACE`, `DEBUG`, `INFO`, `WARN`, `ERROR`, `CRITICAL`, `OFF` |
| HPCLab_ASSIGNMENT_1_GRAPHICS (`OFF`)         | Requires `Qt5`. Enables Graphical Output for Assignment 1 Convolution Task                     |
| RELEASE_TYPE (`Release`)                     | Set the build optimization type. One of `Release`, `Debug`, `MinSizeRel`, `RelWithDebInfo`     |

## Testing

### Running Tests

If the `HPCLab_BUILD_TESTS` option is enabled, you can validate the correctness of your implementation by executing the following commands:

```bash
cd build/test
./test_hpc
```

For assignment 3 (assignments with MPI components), an additional test executable is available to assess your MPI implementations. Execute the following command, replacing `<number-of-processors>` with the desired number of processors:

```bash
cd build/test
mpiexec -n <number-of-processors> ./test_mpi_hpc
```

For assignment 4 (assignments with SYCL components), an additional test executable is available to assess your SYCL implementations. Execute the following command:

```bash
cd build/test
./test_sycl_hpc
```

## Additional Requirements and Recommendations

Most of the software requirements are automatically set up for you by the CMake build system.
This section lists must-haves to compile certain exercises and gives recommendations.

You can format your source and test files according to the defined clang-format by executing in a CMake build directory:

```bash
cmake --build . --target format
```

### Assignment 1

- All exercises of Assignment 1 require an `x86_64` architecture-based CPU with the `AVX` vector instructions.
- You can find helpful advice in the [Intel Intrinsics Guide](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html)
- The image convolution exercise requires the Qt library for **optional** graphical output.
  The option `ASSIGNMENT_1_GRAPHICS` is disabled by default.
  In case you want to run this exercise with graphical output enable the option and install via your favorite package manager the equivalent of:

```bash
apt install qtbase5-dev
```

### Assignment 2

- All exercises of Assignment 2 require `OpenMP`. GNU's `gcc` compiler comes equipped with OpenMP.
  In case of LLVM's `clang`, you need to install

```bash
apt install libomp-dev
```

- You can find helpful advice in the [OpenMP cheatsheet](https://www.openmp.org/wp-content/uploads/OpenMPRefCard-5.1-web.pdf)
  and the paper [Anatomy of high-performance matrix multiplication by Goto et al.](https://doi.org/10.1145/1356052.1356053)
- The MatrixMultiplication Task build upon your results of Assignment 1.
  Hence, you require an `x86_64` architecture-based CPU with the `AVX` vector instructions.
- Shared Memory $\pi$ calculation and quicksort are fully standalone


### Assignment 3

- All exercises of Assignment 3 require `MPI`. You can install the required library via

```bash
apt install libopenmpi-dev
```

- You can find helpful advice in the [Open MPI Documentation](https://www.open-mpi.org/doc/v4.0/)
- The first task on pinning processes to hardware also requires `OpenMP`
- The execution of `MPI` executables happens in the following way:

```bash
mpiexec -n <num-processes> <path-to-executable> 
```

- Exercise 5 asks to use **Scalasca/ Score-P** for performance profiling. Using it is a bit less straightforward.
  - Using this and setting this up is part of the exercise (Yes, one can even make it work with CMake)
  - On the _cluster_, you have easy access to **Scalasca/ Score-P** by using a different stack:
    ```bash
    module unload stack/24.4.0
    module load stack/24.5.0
    # Chose between Intel's MPI or OpenMPI
    module load scalasca/2.6.1-gcc14-<impi|ompi> scorep/8.4-gcc14-<impi|ompi>
    ```
  - On your _local machine_, the easiest setup is via the package manager [spack](https://github.com/spack/spack):
  ```bash
  spack install scalasca@2.6.1 scorep@9.3
  ```
  - To visualize the output of **Scalasca** or the Score-P Wrapper**, use the  **cube** software.
    - Install via `spack install cube@4.8.2` or `brew install fzj-jsc/scalasca/cube` or download here: https://www.scalasca.org/scalasca/software/cube-4.x/download.html
    - This software does not need to be build manually the website provides binaries (for all operating systems! I.e., you can profile on the Cluster and view the results locally)

#### Conjugate Gradient

The program creates `.dat` files which can be visualized interactively via the script `plotData.gnuplot`:

```bash
gnuplot
load "plotData.gnuplot"
```
##### Exercice 5.1 slaska compiling
load the required modules 
```bash
module purge
module load stack/24.5.0
module load scalasca/2.6.1-gcc14-ompi scorep/8.4-gcc14-ompi papi/7.1.0-gcc14
export SCOREP_WRAPPER_INSTRUMENTER_FLAGS="--thread=omp --mpp=mpi"

```
now to build the project


```bash
cd hpc-g2
mkdir build_with_profiler && cd build_with_profiler
cmake .. -DHPCLab_BUILD_ASSIGNMENT_3=TRUE -DHPCLab_BUILD_TESTS=FALSE  -DCMAKE_CXX_COMPILER=scorep-mpic++

cmake --build .
```
##### Exercice 5.2 slaska compiling manual profiling
load the required modules 
```bash
module purge
module load stack/24.5.0
module load scalasca/2.6.1-gcc14-ompi scorep/8.4-gcc14-ompi papi/7.1.0-gcc14
# --nocompiler: Disable automatic function profiling (reduces overhead)
# --user:       Enable manual #ifdef SCOREP_USER_ENABLE regions
export SCOREP_WRAPPER_INSTRUMENTER_FLAGS="--thread=omp --mpp=mpi --nocompiler --user"
```
now to build the project


```bash
cd hpc-g2
mkdir build_with_profiler_manual && cd build_with_profiler_manual
cmake .. -DHPCLab_BUILD_ASSIGNMENT_3=TRUE -DHPCLab_BUILD_TESTS=FALSE -DCMAKE_CXX_COMPILER=scorep-mpic++
cmake --build .
```
and now run the slurm script
### Assignment 4

#### Overall Tipps and Tricks

- You can find helpful advice in the [SYCL Specification](https://github.khronos.org/SYCL_Reference/index.html)
- An open-source implementation is available via [AdaptiveCpp](https://adaptivecpp.github.io/AdaptiveCpp/)
  While the CMake system can set up AdaptiveCpp automatically, we recommend
  installing it locally on your system
  - Depending on the feature set you like to try, this requires a full LLVM/ Clang installation including development headers (e.g. `libclang-18-dev`)!
  - Have a look at [LLVM's page](https://apt.llvm.org) for further references. We recommend `LLVM 18`.
  - You might need to manually pinpoint to the LLVM library if your LLVM installation does not have a plain `libLLVM.so`
  - An exemplary AdaptiveCpp installation could be as follows:
### Assignment 4

#### Overall Tipps and Tricks

- You can find helpful advice in the [SYCL Specification](https://github.khronos.org/SYCL_Reference/index.html)
- An open-source implementation is available via [AdaptiveCpp](https://adaptivecpp.github.io/AdaptiveCpp/)
  While the CMake system can set up AdaptiveCpp automatically, we recommend
  installing it locally on your system
  - Depending on the feature set you like to try, this requires a full LLVM/ Clang installation including development headers (e.g. `libclang-18-dev`)!
  - Have a look at [LLVM's page](https://apt.llvm.org) for further references. We recommend a modern version such as `LLVM 19` or `LLVM 20`.
  - You might need to manually pinpoint to the LLVM library if your LLVM installation does not have a plain `libLLVM.so`
  - An exemplary AdaptiveCpp installation could be as follows:
  ```bash
  git clone git@github.com:AdaptiveCpp/AdaptiveCpp.git && cd AdaptiveCpp
  git checkout v25.10.0
  mkdir build && cd build
  cmake .. -G Ninja
  cmake --build .
  cmake --install . --prefix <path-you-chose> # use this path as CMAKE_PREFIX_PATH for assignment 4 
  ```

#### SCCS Cluster Information

Module-wise you require the following modules:
  ```bash
  module load llvm/19.1.7-gcc-13.3.0-pq6enok ninja/1.13.0-gcc-13.3.0-2miy4ww cmake/3.31.8-gcc-13.3.0-vm756wb cuda/12.9.0-none-none-ilyumgk
  ```

