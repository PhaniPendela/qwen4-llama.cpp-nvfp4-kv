# llama.cpp — NVFP4 KV Cache & Zen 4 IQ3/IQ2 Patch Fork

> **Attribution & Fork Notice:**
> This repository is an **unofficial patch fork** of [**`ggml-org/llama.cpp`**](https://github.com/ggml-org/llama.cpp), branched from upstream `master` commit [`8d406b03ce1e887e2ddee934e00960143bfc9d69`](https://github.com/ggml-org/llama.cpp/commit/8d406b03ce1e887e2ddee934e00960143bfc9d69) (2026-12-14, *"CUDA: write the q8_1 rows of RMS_NORM\*w for the matmuls that read it (#34122)"*).
>
> All credit for `llama.cpp`, `ggml`, the `block_nvfp4` quantization format, Qwen4 architecture support, and the GPU MoE cache belongs to **Georgi Gerganov and The ggml authors**. The original upstream README is preserved unchanged in [`UPSTREAM_README.md`](UPSTREAM_README.md), and the original MIT [`LICENSE`](LICENSE) is preserved intact.

---

## What This Fork Adds (3 Commits on Top of Upstream `8d406b0`)

1. **`c500e88` — Native NVFP4 KV Cache (`-ctk nvfp4 -ctv nvfp4`, CPU + Blackwell `sm_120a` CUDA)**
   - Adds `GGML_TYPE_NVFP4` KV cache allocation and CLI support across `llama-kv-cache.cpp` and `common/arg.cpp`.
   - Implements CUDA `sm_120a` kernels using Blackwell native FP4/FP8 intrinsics:
     - `SET_ROWS` (`k_set_rows_nvfp4` in `ggml/src/ggml-cuda/set-rows.cu`) — **2.07× faster than `q8_0`** on RTX 5060 (`198.3 µs` vs `410.7 µs`).
     - `GET_ROWS` (`get_rows_cuda_q<QK_NVFP4, 1, dequantize_nvfp4>` in `getrows.cu`) — required for Qwen4's QSA Lightning Indexer (`32.4 µs`, **1.33× faster than `f16`**).
     - `CPY` (`cpy.cu`, `cpy-utils.cuh`) & `dequantize_nvfp4` (`dequantize.cuh`).
     - `FLASH_ATTN_EXT` vector decode & prefill (`fattn-common.cuh`, `fattn-vec.cuh`, `fattn.cu`, plus generated `fattn-vec-instance-*nvfp4*.cu`) — **12.0% faster than `q8_0`** decode (`465.8 µs` vs `529.4 µs`).
   - Verified with `test-backend-ops`: **562/562 PASS** on CPU (`ggml-cpu-zen4.dll`) and **524/524 PASS** on CUDA0 (`RTX 5060 sm_120`).

2. **`625e43f` — Sparse Indexer KV Decoupling (`-cti` / `--cache-type-idx`)**
   - Adds `--cache-type-idx` / `-cti` (default: inherit `-ctk`) so models with a QSA Lightning Indexer (such as Qwen4) can independently choose indexer KV precision (e.g., `-ctk nvfp4 -ctv nvfp4 -cti f8_e4m3` or `-cti nvfp4`) without sharing main KV scale buffers.

3. **`9a2de40` — x86 AVX-512BW/F CPU Kernels for `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XXS`**
   - Replaces 12-instruction AVX2 sign-bit expansion and 1 KB parity-sign table lookups in `ggml/src/ggml-cpu/arch/x86/quants.c` with 1-instruction AVX-512BW masked byte negation (`_mm256_mask_sub_epi8` / `_mm512_mask_sub_epi8`), a 128-byte L1-hot parity mask table, and AVX-512F 16-way masked gather for `iq3_s`.
   - Verified with `test-backend-ops -b CPU -o MUL_MAT`: **291/291 PASS** (`iq2_xxs` +25.8%, `iq3_xxs` +11.2%, `iq2_s` +8.3%, `iq3_s` +4.9% on Ryzen 5 7500F).

---

## Verified Benchmark Results (Windows, 128K Context, Vision ON)

- **Hardware:** NVIDIA RTX 5060 8 GB (`sm_120`) · AMD Ryzen 5 7500F (6C/12T Zen 4) · 32 GB DDR5-6000
- **Model:** Qwen4-35B-A3B GSQ-RCO `IQ3_XXS` + Q8_0 SSD n-gram table + BF16 `mmproj` (on GPU)
- **Strict Memory Caps:** `≤ 6,144 MiB` card-wide VRAM delta · `≤ 14,336 MiB` Windows available-RAM drop · `12 GiB` process working-set cap · 5 s watchdog

| Metric | Baseline `llama.cpp` *(default 128K + Vision)* | Flag-Tuned Upstream *(`b13171`, `q8_0`, `mc350, ub512, -t 12`)* | This Fork — Kernels Only *(NVFP4 KV + Zen 4 AVX-512, `mc350, ub512, -t 10`)* | This Fork — Max Hardware Opt *(reinvested VRAM → `mc800, ub1024, cs0.95, -t 10`)* |
|---|---:|---:|---:|---:|
| **Fits 6 GB VRAM / 14 GB RAM?** | No (`7,092 MiB` / `16 GB+`) | Yes (`5,983 MiB`) | Yes (**`5,068 MiB`**, `−915 MiB`) | Yes (`6,056 MiB`) |
| **128K KV Buffer** | `1,700–3,200 MiB` | `1,700 MiB` (`q8_0`) | **`900 MiB`** (`nvfp4`, `−47%`) | **`900 MiB`** (`nvfp4`, `−47%`) |
| **Decode (`mix` median)** | `26–33 tok/s` | `36.7 tok/s` | `36.5 tok/s` | **`41.7 tok/s`** (`+13.6%`) |
| **8K Prefill** | — | `507 tok/s` | `518 tok/s` (`+2.2%`) | **`768 tok/s`** (`+51.6%`) |
| **125K Prefill (`124.8K` tok)** | — | `781 tok/s` | `785 tok/s` | **`1,092 tok/s`** (`+39.8%`) |
| **125K Decode** | — | `33.2 tok/s` | `33.0 tok/s` | **`35.7 tok/s`** (`+7.5%`) |
| **Image Read (`v2`, 2 tasks)** | `26–46s` *(1 img)* | `16.5s` | `16.2s` | **`13.1s`** (`−20.5%`) |
| **Canonical Suite Wall Time** | — | `341.7s` | `345.8s` | **`282.4s`** (`−17.4%`) |
| **20-Task Vision / 125K Needle** | — | `18–19/20` / `3/3` | `22/22` subset / `3/3` | **`20/20` (`174/174`) / `3/3`** |
| **Busy-Desktop Decode Loss** | — | `−17.0%` (`-t 12`) | **`−0.3%`** (`-t 10`) | **`−0.3%`** (`-t 10`) |

> **Note on `LLAMA_ATTN_ROT_DISABLE=1`:** For Qwen4 (which is QAT-trained for unrotated NVFP4 KV), setting `LLAMA_ATTN_ROT_DISABLE=1` improved both quality (`−4.3%` mean KLD, `−7.9%` tail KLD vs F16 at 4K, PPL `4.3515`) and prefill speed (`+10.8%`). It is kept as an opt-in runtime environment variable so non-QAT models preserve default llama.cpp Hadamard rotation.

---

## Building on Windows (LLVM Clang + CUDA 13.5 Blackwell)

Matching upstream `llama.cpp`'s split Windows release build (`ggml-cpu-*` built with LLVM Clang + OpenMP 5.1; `ggml-cuda.dll` built with MSVC + NVCC):

### 1. Build CPU backends & server (LLVM Clang + `libomp.dll`)
> **Important Windows OpenMP gotcha:** When running inside a Visual Studio `vcvarsall.bat` shell, CMake can pick MSVC's older `libomp140.x86_64.dll` instead of LLVM's `libomp.dll`, costing ~6% on MoE CPU decode. Explicitly point `OpenMP_libomp_LIBRARY` to LLVM's `libomp.lib`.

```cmd
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64
set "LIB=C:\Program Files\LLVM\lib;%LIB%"

cmake -S . -B build-cpu -G "Ninja Multi-Config" ^
  -DCMAKE_TOOLCHAIN_FILE=cmake/x64-windows-llvm.cmake ^
  -DGGML_NATIVE=OFF ^
  -DGGML_BACKEND_DL=ON ^
  -DGGML_CPU_ALL_VARIANTS=ON ^
  -DGGML_OPENMP=ON ^
  -DOpenMP_libomp_LIBRARY="C:/Program Files/LLVM/lib/libomp.lib"

cmake --build build-cpu --config Release --target llama-server llama-bench llama-perplexity llama-cli test-backend-ops ggml-cpu-zen4 ggml-cpu-x64
copy /Y "C:\Program Files\LLVM\bin\libomp.dll" "build-cpu\bin\Release\"
```

### 2. Build CUDA Blackwell backend (`ggml-cuda.dll`, `sm_120a`)
```cmd
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64

cmake -S . -B build-cuda -G "Ninja Multi-Config" ^
  -DGGML_BACKEND_DL=ON ^
  -DGGML_NATIVE=OFF ^
  -DGGML_CPU=OFF ^
  -DGGML_CUDA=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=120 ^
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3;nvfp4-nvfp4"

cmake --build build-cuda --config Release --target ggml-cuda
copy /Y "build-cuda\bin\Release\ggml-cuda.dll" "build-cpu\bin\Release\"
```
*(Ensure CUDA 13.5 runtime DLLs `cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll` are in `build-cpu\bin\Release\` or on `PATH`.)*

### Example Launch Flags (Qwen4-35B-A3B, 128K + Vision ON, 6 GiB VRAM cap)
```powershell
$env:LLAMA_ATTN_ROT_DISABLE = "1"
.\llama-server.exe `
  -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf `
  --mmproj mmproj-Qwen4-35B-A3B-BF16.gguf `
  -ngl 999 --fit off -c 131072 -np 1 -kvu --cache-ram 0 --ctx-checkpoints 4 `
  -ctk nvfp4 -ctv nvfp4 -cti nvfp4 -fa on `
  -b 2048 -ub 1024 -t 10 -tb 10 -lm mmap -lzm auto `
  --n-cpu-moe 40 --moe-cache-mib 800 --moe-cache-cpu-share 0.95 `
  --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --no-context-shift
```

---

## Sources, Credits & License Audit

| Project / Source | Role in This Work | License |
|---|---|---|
| [**`ggml-org/llama.cpp`**](https://github.com/ggml-org/llama.cpp) (base commit `8d406b03ce1e887e2ddee934e00960143bfc9d69`) | Upstream codebase, `ggml`, `block_nvfp4` type, FlashAttention/CUDA infrastructure, MoE cache, Qwen4 support, Windows build system | **MIT License** (`Copyright (c) 2023-2026 The ggml authors`) |
| `ggml-org/llama.cpp` discussions & PRs ([`#13870`](https://github.com/ggml-org/llama.cpp/pull/13870), [`#21038`](https://github.com/ggml-org/llama.cpp/pull/21038), [`#23760`](https://github.com/ggml-org/llama.cpp/pull/23760), [`#27773`](https://github.com/ggml-org/llama.cpp/pull/27773), [`#34122`](https://github.com/ggml-org/llama.cpp/pull/34122)) | Community design references for quantized KV cache, NVFP4 Blackwell support, and QSA sparse indexer behavior | **MIT License** |
| [**`sybil-solutions/inference-optimisation-skill`**](https://github.com/sybil-solutions/inference-optimisation-skill) | Structured benchmarking, ceiling analysis, noise-controlled A/B testing, and 6-gate qualification methodology (used externally; not bundled in this repo) | **MIT License** |
| [**`vllm-project/vllm`**](https://github.com/vllm-project/vllm) (`csrc/nvfp4_kv_cache_kernels.cu` & Qwen4 indexer recipe) | **Conceptual / architectural reference only** (Qwen4 unrotated NVFP4 QAT KV cache & FP8 indexer dtype). **Zero code was copied from vLLM**; all CUDA kernels here were written from scratch against `ggml`'s native `block_nvfp4` (`QK_NVFP4=64`) layout and `ggml-cuda` templates. | **Apache-2.0 License** *(reference only; no vLLM code included)* |
| **Qwen4-35B-A3B** (Alibaba Qwen Team) & **GSQ-RCO IQ3_XXS GGUF** (ISTA-DASLab) | Benchmark target model and quantization | **Apache-2.0 License** |

### License
This fork retains the original **MIT License** of `ggml-org/llama.cpp` — see [`LICENSE`](LICENSE). All modifications introduced in commits `c500e88`, `625e43f`, `9a2de40`, and this README are likewise licensed under the **MIT License**.
