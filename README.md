# Cluster-Based Batch kNN Search

C++17 implementation of exact Euclidean kNN search for batches of new queries against a fixed reference set.

## Full paper

[`full_paper.pdf`](full_paper.pdf) is the full version of our paper, including the appendices.

## Methods

| Method | Paper label | Search |
| --- | --- | --- |
| `point` | Point-wise Δ-Tree | Point-wise Δ-Tree search |
| `batch` | Bh | Serial collective Δ-Tree search with the heuristic capacity by default |
| `model` | Bo | Serial collective Δ-Tree search with capacity selected by the cache-aware model |
| `parallel` | Bp | Collective Δ-Tree search across independent query clusters |
| `scan` | Scan | Exhaustive sequential scan |
| `idistance` | iDistance | Exact iDistance search with radius-sorted partitions |
| `faiss` | FAISS | FAISS IndexFlatL2 |
| `faiss --threads 16` | FAISS-P | Single-query FAISS searches dispatched across CPU workers |
| `nanoflann` | Nanoflann | Exact nanoflann KD-tree search |
| `nanoflann --threads 16` | Nanoflann-P | Single-query nanoflann searches dispatched across CPU workers |

`DeltaTree` orders a shared PCA basis by decreasing variance. `TreeOptions::dimensions` and `--pca-dims` configure the positive, nondecreasing prefix sizes for the non-leaf levels. The final prefix applies to deeper levels. The default sequence is 4, 8, 16, 32, and 64, capped at the input dimension. Search uses the current level's PCA space for cluster bounds and full-dimensional distances for leaf candidates.

`BatchSearch` uses full-dimensional k-means anchors, nearest-anchor assignment and query-cluster radii in the deepest PCA space, and shared best-first traversal. Its `append` interface extends an existing result table after all the cluster searches finish.

`select_capacity` samples point-wise leaf visits, fits mean enclosing volume from two trial clusterings of the base queries, and minimizes the model's four cost terms over admissible integer capacities. A hardware profile can override the constants in `HardwareCosts`. Each profile line contains a field name followed by its values. The reported estimated cycles describe the model objective. If calibration yields no admissible candidate, the batch uses the heuristic anchor count.

## Build and input

CMake 3.19 or later, a C++17 compiler, and Eigen 3.3 or later are required.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Sequential scan, iDistance candidate verification, and Δ-Tree leaf search share an FP32 SIMD screen and FP64 candidate verification. iDistance uses FP64 radii for its radial bounds.

`-DKNNBATCH_NATIVE=ON` enables `-march=native` and requests `-mprefer-vector-width=512` when the compiler and native AVX-512 target support it. The model's default `simd_lanes` reflects the build target. It uses 16 for the AVX-512 preference, 8 for AVX, 4 for SSE or NEON, and 1 for a scalar build. If compiler output or profiling shows a different effective width, set `simd_lanes` in the `--hardware` profile, for example `simd_lanes 8` for 256-bit FP32 vectors.

`KNNBATCH_USE_FAISS` enables the installed FAISS C++ package with OpenMP. Its CPU workers share one read-only index and run one query per call with one OpenMP thread per worker. `KNNBATCH_USE_NANOFLANN` enables an installed nanoflann header. Both baselines use their library's native tie handling. `KNNBATCH_USE_HDF5` and `KNNBATCH_USE_ITT` enable HDF5 input and Intel VTune task markers, respectively.

Provide whitespace-separated text, `.fbin`, `.fvecs`, `.u8bin`, or `.bvecs` vectors. The binary formats use little-endian 32-bit shape fields followed by float32 or unsigned-byte coordinates. When HDF5 support is enabled, use `--dataset-key` to select a two-dimensional numeric dataset in a `.h5` or `.hdf5` file. Rows represent vectors.

## Run a method

```sh
./build/batch_knn model --references I.fbin --base U.fbin --queries W.fbin --k 10 --profile
```

`--data FILE` creates a random 50/25/25 split into the reference set, base queries, and new queries. For a specified split or input size, provide the three files directly. Use `--help` for index and model parameters. `--output FILE` writes query row, reference row, and squared distance to a new tab-separated file. Row indices are zero-based within their input sets.

The program reports the elapsed time for processing the new queries. The `model` method also reports the combined time for Δ-Tree construction and model calibration and selection. `--profile` requests CPU cycles for point-wise and serial batch Δ-Tree search where supported. To measure L1, L2, and LLC miss rates and memory-stall cycles with VTune, collect a Memory Access profile and select the `query search` task.
