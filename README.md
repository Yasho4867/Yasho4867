## Yash Bharadwaj

**ML Systems Engineer & Independent Researcher · Creator of [Lucid Machines](https://lucidmachines.co)** · Low-Rank MoE Optimization · Sub-Quadratic Attention · GPU Kernel Engineering

[![Website](https://img.shields.io/badge/Lucid_Machines-lucidmachines.co-111111?style=flat-square)](https://lucidmachines.co)
[![Aksa Optimizer](https://img.shields.io/badge/Aksa-lucid--machines%2Faksa-d99b76?style=flat-square)](https://github.com/lucid-machines/aksa)
[![Paper PDF](https://img.shields.io/badge/Paper-aksa.pdf-222222?style=flat-square)](https://lucidmachines.co/papers/aksa.pdf)
[![Email](https://img.shields.io/badge/Email-founder%40lucidmachines.co-333333?style=flat-square)](mailto:founder@lucidmachines.co)

---

### Research & Systems Focus

- **Sub-Byte MoE Optimization ([Aksa](https://github.com/lucid-machines/aksa)):** Activation-guided low-rank optimization using online Block-Oja subspace tracking, triangular low-rank second-order moments, and a zero-byte orthogonal tail step. Enables full-parameter fine-tuning of 6.92B `OLMoE-1B-7B` on a single 40 GB A100 at **0.0685 B/param (0.55 bits/param)** unquantized expert state (`27.85 GB` peak VRAM vs OOM for FP32 and 8-bit AdamW; `+19.8%` faster than APOLLO).
- **Sub-Quadratic & Constant-State Attention:** Chunked Gated Linear Attention (GLA) and Gated DeltaNet with fused Triton recurrent scans (`48–64 KiB/layer` constant state, `99.8%` KV-cache reduction vs Softmax SDPA, `100.0%` MQAR recall).
- **Unified AI Lab & GPU Kernel Stack ([Lucid Machines / Polysom Studio](https://github.com/lucid-machines/LucidMachines)):** One native interface for architecture design, training, fine-tuning, live metrics, and local inference — backed by custom Triton/CUDA kernels (`NVFP4`, `FP8`, `Muon`, `GLA`, chunked cross-entropy, sparse scatter-gather `MoE_FFN`, and dual-stream `LayerStreamingEngine`).

---

### Flagship Releases & Verified Benchmarks

| Release | Scope | Verified Highlight | Links |
| :--- | :--- | :--- | :--- |
| **Aksa** *(Paper 1)* | Full-param 6.92B MoE (`OLMoE-1B-7B`, 1× 40 GB A100) | `27.85 GB` peak VRAM · `0.55 bits/param` expert state · `518 tok/s` (`AdamW` & `8-bit AdamW`: OOM) | [Code](https://github.com/lucid-machines/aksa) · [PDF](https://lucidmachines.co/papers/aksa.pdf) |
| **Aksa** *(Chinchilla 300M)* | Single-epoch 199.5M Mixtral-MoE pretraining (`A100-80GB`) | Strictly Pareto-dominates `APOLLO` across loss (`3.7138` vs `3.7359`), memory (`0.345` vs `0.376 B/p`), and speed (`55.8k` vs `53.0k tok/s`) | [Code](https://github.com/lucid-machines/aksa) · [Benchmarks](https://github.com/lucid-machines/LucidMachines/blob/main/CLAIMS.md) |
| **Aksa + Muon** *(3-Seed)* | 199.5M Mixtral-MoE (8 optimizers × 3 seeds) | `3.8387 ± 0.0064` val loss (`PPL 46.47`) vs `AdamW` `4.0411` at `12.8×` less total optimizer state | [Benchmarks](https://github.com/lucid-machines/LucidMachines/blob/main/CLAIMS.md) |
| **Polysom Studio** | Unified native desktop studio & `kcx` CLI | Architecture design, training, fine-tuning, live metrics, and local inference in one native `.NET 10` + C++/CUDA engine | [Repo](https://github.com/lucid-machines/LucidMachines) · [Site](https://lucidmachines.co) |

---

### Core Technical Stack

| Layer | Technologies |
| :--- | :--- |
| **Languages & Native ABI** | `Python`, `C`, `C++`, `CUDA`, `C# (.NET 10 / WebView2)`, `x86-64 AVX2 / OpenMP` |
| **DL & Custom Kernels** | `PyTorch`, `Triton`, `CUDA Graphs`, `NVFP4 / FP8 / BF16 Tensor Cores`, `Block-Oja`, `Muon (Polar Express / Newton-Schulz)`, `GLA / DeltaNet` |
| **Systems & Distribution** | `FastAPI`, `LayerStreamingEngine`, `DiskNVFP4StreamingEngine`, `GitHub Actions CI`, `Sigstore`, `Inno Setup`, `LaTeX / Tectonic` |
