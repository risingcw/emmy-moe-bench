# Build and verify

Run commands from the repository root. On Linux the smallest setup is Python 3.12 with its standard library. Add a C11 compiler, a C++17 compiler and Make for native replay. The full portable check also needs Bash, CMake 3.20 or later, CTest and Node.js 22.

## One command for local checks

```bash
./scripts/check.sh
```

The script builds with both Make and CMake, runs tests, compares saved CPU counters and experiment plans, then writes HTML, CSV and SQLite files into a new directory under `runs/`. The upstream CPU check skips when its dependencies are absent. The report needs no npm packages. Node runs only the JavaScript tests.

## Build the CPU sweep

```bash
make native
python3 -m emmy_moe.native
```

For an out-of-tree build and direct tests of the C API and executable use CMake. Python's native verifier expects the Make output directory, so keep the Make build for that verifier.

```bash
cmake -S . -B runs/build -DCMAKE_BUILD_TYPE=Release
cmake --build runs/build --parallel 2
ctest --test-dir runs/build --output-on-failure
```

To include the optional CUDA executable in a CMake build, point CMake at an installed CUDA toolkit. Select a single supported compute capability. The CTest cases still run on CPU.

```bash
cmake -S . -B runs/ada -DEMMY_BENCH_CUDA=ON -DEMMY_BENCH_SM=89
cmake --build runs/ada --target sweep-sm89
```

## Build the CUDA cross-check

Use a CUDA toolkit with NVCC. The first command builds offline. The second requires a compatible GPU and checks every resident count against the CPU implementation. Replace 89 with 86 for A10 or 120 for RTX 5090.

```bash
make cuda SM=89
python3 -m emmy_moe.native --sm 89
```

The CUDA histogram counts permanent hits. It discards time order, so the C implementation still computes movable-slot hits and evictions. The CUDA source and the PTX emitted by Emmy implement distinct checks.

## Reproduce the Emmy compiler results

Use Linux x86-64 and Python 3.12. The CPU wheel setup below is separate from the GPU serving environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
make check
python -m emmy_moe.replay --verify
python -m emmy_moe.codegen --assemble
```

The expert-order interface comes from [Emmy PR #1541](https://github.com/cloudrift-ai/emmy/pull/1541). The [contract check](../emmy_moe/contract.py) loads the pinned draft's serving modules alongside the released compiler wheel. It checks the checkout revision and the runner's hash before running synthetic CPU tensors.

```bash
git init -q ../emmy-1541
git -C ../emmy-1541 fetch --depth 1 https://github.com/cloudrift-ai/emmy.git c35a9fd46bf107de282c89e684ab035a90ca1cd6
git -C ../emmy-1541 checkout --detach FETCH_HEAD
OMP_NUM_THREADS=1 python -m emmy_moe.contract ../emmy-1541
```
