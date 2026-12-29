# Tensor Core experiments

`tensor_core_experiments.ipynb` measures how much Tensor Cores speed up GPT-2 (124M) training in [llm.c](https://github.com/karpathy/llm.c). It builds and runs four configurations of the same code:

| Configuration | Build and run options | Matrix multiplications run on |
|---|---|---|
| `fp32_noTC` | `PRECISION=FP32`, run with `-f 0` | FP32 CUDA cores |
| `fp32_tf32` | `PRECISION=FP32`, run with `-f 1` | Tensor Cores, TF32 |
| `bf16` | `PRECISION=BF16` (default) | Tensor Cores, BF16 |
| `bf16_flash` | `PRECISION=BF16 USE_CUDNN=1` | Tensor Cores, BF16, cuDNN flash attention |

For each one it reports the correctness test (`test_gpt2cu`), time per step and tokens/s, peak GPU memory, validation loss, and the time and Tensor Core use of every kernel (Nsight Compute). Two extra sections check FP32 accuracy with and without `--use_fast_math`, and test the `GEMM_AUTOTUNE` option of this repository in BF16.

## How to run

1. Open the notebook in Google Colab and choose a GPU runtime with compute capability 8.0 or higher (A100, L4). The T4 has no TF32 or BF16 Tensor Cores.
2. Run all cells. A full run takes about 30 to 40 minutes on an L4.
3. Results are written to `/content/results/tensorcores-<date>`, and the last cell downloads them as a zip. To save them to Google Drive instead, set `SAVE_TO_DRIVE = True` in the first cell.

The notebook installs what it needs: the CUDA 12.6 toolkit (llm.c does not compile with CUDA 13), cuDNN and the cuDNN frontend (v1.8.0). It uses llm.c commit `f1e2ace`, the GPT-2 starter pack, and `B=1`, `T=1024`; these can be changed in sections 1 and 3.

## Output files

| File | Content |
|---|---|
| `summary.csv` | One row per configuration: ms/step, tokens/s, speed-up, peak memory, validation loss, matmul Tensor Core use |
| `kernels_<config>.csv`, `ncu_<config>.ncu-rep` | Per-kernel Nsight Compute results (open the `.ncu-rep` files in Nsight Compute) |
| `test_<build>.txt` | `test_gpt2cu` output |
| `time_<config>_run<n>.txt`, `mem_<config>.txt` | Training logs of the timing runs, and GPU memory samples |
| `val_<config>.txt`, `loss_curves.pdf` | Validation-loss runs and training-loss plot |
| `fastmath_test.csv`, `summary_autotune.csv` | Results of the two extra sections |
| `environment.txt`, `config.txt` | GPU, driver, CUDA and llm.c versions, and the workload |

## Results (NVIDIA L4, B=1, T=1024)

| Configuration | ms/step | tokens/s | Speed-up | Peak memory | Val. loss (200 steps) |
|---|---|---|---|---|---|
| FP32, no Tensor Cores | 135.1 | 7,579 | 1.00× | 3.8 GB | 3.656 |
| FP32 + TF32 | 79.0 | 12,962 | 1.71× | 3.8 GB | 3.663 |
| BF16 | 45.4 | 22,577 | 2.98× | 2.7 GB | 3.658 |
| BF16 + flash attention | 38.8 | 26,419 | 3.49× | 2.5 GB | 3.658 |
