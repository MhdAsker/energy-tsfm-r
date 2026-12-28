# Phase 2 compute benchmark

The workstation has an Intel Core i5-12450H with 8 physical cores, 12 logical
threads and 16.9 GB RAM. The machine also detected a 4 GiB GeForce GTX 1650.
The installed PyTorch build was `2.15.0+cpu`. All empirical results use CPU
float32 inference with four intra-op threads per process. CUDA and FP16 are
available in the adapter with a CUDA-enabled PyTorch installation. GPU memory
remains unmeasured on this run.

| Model | Parameters counted from weights | Checkpoint file | Cached smoke load | Smoke mean time per forecast | Smoke throughput | Sampled process RSS |
|---|---:|---:|---:|---:|---:|---:|
| Chronos-3 Mini, F4 | 46,430,990 | 92.88 MB | 0.35 s | 180 ms | 5.57/s | 0.86 GB |
| Chronos-2, F4 | 119,477,664 | 477.93 MB | 0.69 s | 615 ms | 1.62/s | 1.16 GB |
| Chronos-Bolt Mini, F0 | 21,236,096 | 84.96 MB | 0.18 s | 92 ms | 10.81/s | 0.74 GB |

Smoke batches contain eight 2025 validation origins at 60 minutes and 288
history steps. Bolt uses only price and rolls its native 64-step head forward.
Amortized forecast time divides each measured inference call by the number of
origins in that call. The sampled RSS includes the Python runtime, data and
loaded models. Samples are taken after a batch and can miss transient peaks.
Checkpoint sizes refer to disk bytes before runtime conversion to float32.

The steady-state `compute.csv` records total inference time, forecasts per
second, mean and P95 batch-amortized latency, sampled process RSS, cached load
time and checkpoint bytes for every completed experiment and lead. Some
evaluation processes overlapped on the CPU, so these numbers are workload
measurements on this machine. Feature assembly, disk writes and baseline
training sit outside inference timings.

| 60-minute run | Mean ms per origin | P95 ms per origin | Forecasts/s | Sampled RSS |
|---|---:|---:|---:|---:|
| Chronos-3 Mini, price only | 16.7 | 17.9 | 60.04 | 0.73 GB |
| Chronos-3 Mini, F4 spread | 258.6 | 292.4 | 3.87 | 0.79 GB |
| Chronos-3 Mini, selected F2 spread | 174.0 | 184.4 | 5.75 | 0.76 GB |
| Chronos-2, price only | 50.1 | 55.8 | 19.98 | 1.02 GB |
| Chronos-2, F4 direct | 772.0 | 827.7 | 1.30 | 1.08 GB |

Using the observed throughput as a simple budget for 32,840 matched
deliveries, a single F2 spread Mini replay would take around 1.6 hours of
inference. F4 direct Chronos-2 would take about seven hours. A complete
multi-lead sweep would require substantially more time. Live single-origin
latency can differ from these amortized measurements.

The text experiment took 34.31 s for 72 predictions across three conditions,
including the local text model's first load. The Qwen3-Embedding-0.6B
checkpoint adds about 1.2 GB on disk. Text timing and memory should be budgeted
separately from numerical-only Mini inference.

The runtime records Python package versions and the input configuration and
panel SHA-256 values in `artifacts/phase2/environment.json`. Measured software
includes Chronos 3.0.0, Transformers 5.27.1, XGBoost 2.1.3, scikit-learn
1.10.0, pandas 2.2.3 and NumPy 2.0.2.
