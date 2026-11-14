<div align="center">
  <h1>Yash Bhardwaj</h1>
  <p><strong>AI Systems &amp; Deep Learning Researcher</strong> &middot; Sub-Quadratic Attention &middot; Riemannian Optimization &middot; GPU Kernel Engineering</p>
  <p>
    <a href="https://github.com/Yasho4867/triune"><img src="https://img.shields.io/badge/Flagship-Triune_AI-111827?style=flat-square" alt="Triune AI"/></a>
    <a href="mailto:yash@triune.ai"><img src="https://img.shields.io/badge/Research-yash%40triune.ai-1F2937?style=flat-square" alt="yash@triune.ai"/></a>
    <a href="mailto:yashbharadwaj456@gmail.com"><img src="https://img.shields.io/badge/Contact-yashbharadwaj456%40gmail.com-374151?style=flat-square" alt="Email"/></a>
  </p>
</div>

---

### Research & Systems Focus

I design memory-bounded transformer architectures, Riemannian subspace optimizers, and low-level GPU/CPU execution runtimes targeting resource-constrained and long-context regimes.

- **Sub-Quadratic & Constant-State Attention**: Chunked Gated Linear Attention (GLA) and Gated DeltaNet with fused Triton recurrent scans maintaining bounded $O(1)$ recurrent state (`48.0–64.0 KiB`/layer up to `16,384` tokens; `99.8%` cache reduction vs. Softmax SDPA) and `100.0%` standard + `100.0%` key-overwrite associative recall (MQAR).
- **Riemannian Subspace Optimization**: Tri-tier partitioned optimization (`CentroidSteer` on $\operatorname{St}(r+1, d)$ via batched `sCholQR2` + Kahan-Parlett routing centroid steering, 5th-order Newton-Schulz `Muon`, and `AdamW`), compressing routed MoE expert state memory by `98.4%` (`0.128 B/param`; `4.54 B/param` model-wide or `1.27 B/param` with 8-bit Tier 3).
- **High-Throughput Execution & Kernels**: Vocabulary-tiled chunked cross-entropy (`-91.3%` transient VRAM with exact gradients), default sparse scatter-gather `MoE_FFN`, compacted per-token CALM exits, exact `T=0` greedy + Leviathan et al. `T>0` speculative rejection sampling, and dual-stream DMA layer virtualization (`TriuneStudio.exe` + `libtriune_core`).

---

### Primary Research Preprints & Codebase

#### [Triune AI (`Yasho4867/triune`)](https://github.com/Yasho4867/triune)
An end-to-end transformer architecture, optimizer suite, native C/AVX2/CUDA/Triton runtime, and Windows `.NET 10` desktop IDE (`TriuneStudio.exe` / `TriuneStudioSetup.exe`).

| Area | Verified Measurement (NVIDIA RTX 5070, PyTorch `2.14.1+cu132`, CUDA `13.2`) |
| :--- | :--- |
| **CentroidSteer Paper** | *Activation-Guided Low-Rank Subspace Optimization on the Stiefel Manifold for Sparse MoE* — `0.128 B/p` Tier 2 state; TOST equivalence within `±0.01` nats (`p = 1.52e-7`, `N = 12` FineWeb-Edu continuation seeds); `83.76%` `sCholQR2` fast-path survival across `11,832` live calls |
| **Triune Systems Paper** | *A Memory-Virtualizing & Constant-State Transformer Architecture* — `99,074 tok/s` prefill (`B=1, T=2048`) and `87 tok/s` decode on `90.79M` (`64.21M` active) checkpoint; `+19.7%` LoRA throughput vs. Unsloth (`26,720` vs. `21,445 tok/s`) |
| **Sparse MoE & Exits** | Default sparse `MoE_FFN` up to `7.58x` (`384d, N=4096`) and `5.45x` (`1536d, k=2, N=4096`); `79.0 tok/s` greedy exact-match speculative decode (`40.0%` accept); `62.03 tok/s` rejection sampling (`T=0.7`) |
| **Tokenization & Loss** | `2.65x` held-out lossless text compression (`expand` mode `0.0` max logit diff vs. base); `-91.3%` peak cross-entropy VRAM (`N=8,192, V=32,000`) |

---

### Core Technical Stack

| Domain | Stack & Primitives |
| :--- | :--- |
| **Languages & ABI** | `Python`, `C`, `C++`, `CUDA`, `C# (.NET 10 / WebView2)`, `x86-64 AVX2 / OpenMP` |
| **DL & Kernels** | `PyTorch`, `Triton`, `CUDA Graphs`, `BF16 / FP8 / NF4 Tensor Cores`, `sCholQR2`, `Newton-Schulz` |
| **Systems & Tooling** | `FastAPI`, `LayerStreamingEngine`, `GitHub Actions CI`, `LaTeX / PGF` |