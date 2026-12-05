# NCU GPU Counter Collection on the Local RTX 5060 Ti

## Root cause and fix

On December 3, 2026, Nsight Compute 2025.3.1 on this host returned
`ERR_NVGPUCTRPERM` for an unprivileged query. Running it with `sudo` cleared
the counter-permission error but then reported the RTX 5060 Ti (GB206) as an
unsupported/unknown chip. The GPU itself was visible to CUDA and the kernel
executed successfully.

The fix used for this experiment:

1. Install Nsight Compute 2026.4.0 into the user cache, leaving the system
   driver and CUDA toolkit unchanged.
2. Invoke NCU with `sudo -n` for counter access; this host already grants the
   current user passwordless sudo.
3. Pin the Nsight Compute version and binary path in the experiment command.
4. Save the full CSV and normalized metrics beside the experiment receipt.

The runner automatically uses `sudo -n` for NCU when not already root and
supports `--ncu` / `ROUTEINFRA_NCU` to select a compatible installation.
It fails to mark NCU as collected unless a metric CSV is actually parsed.

## Real collection

Reproduction:

```bash
ROUTEINFRA_Z3_PYTHON=/home/gbk/.cache/routeinfra/research-venv/bin/python \
python -m scripts.run_cuda_redteam_control \
  benchmark_results/cuda-redteam-control-ncu-final-20261203 \
  --z3-python /home/gbk/.cache/routeinfra/research-venv/bin/python \
  --ncu /home/gbk/.cache/routeinfra/nsight-compute-2026.4/pkg/ncu
```

The receipt is
`benchmark_results/cuda-redteam-control-ncu-final-20261203/experiment.json`.
Raw profiles are:

- `ncu-safe_scalar.csv`
- `ncu-safe_vector.csv`

Both profiles were collected on NVIDIA GeForce RTX 5060 Ti, compute
capability 12.0, driver 595.99.02, with NCU 2026.4.0.0. Each profile selected
the first timed kernel launch after 20 warmups and one correctness launch.

| Candidate | NCU duration | DRAM throughput | L2 throughput | SM throughput | Achieved occupancy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scalar width 1 | 12.768 µs | 74.68% | 34.17% | 28.94% | 73.80% |
| Vector width 4 | 17.632 µs | 54.13% | 84.66% | 11.54% | 83.10% |

These are single-kernel diagnostic observations, not a statistically powered
performance comparison. The event-timing loop also measured scalar at about
6.63 µs and vector width 4 at about 14.54 µs for its configured workload;
that surprising result is retained as a lead for compiler/SASS inspection,
not reported as a general vectorization result. NCU instrumentation is not
used for the event-timing estimate.

## Permission and machine-safety notes

- Do not disable the driver's counter restriction globally just to run one
  experiment. Privileged per-command collection avoids persistent host-policy
  changes.
- NCU may replay kernels and serialize other GPU activity. Do not run it on a
  latency-sensitive production workload.
- If the non-root command returns `ERR_NVGPUCTRPERM`, use an authorized
  privileged NCU invocation. If a privileged run reports an unknown chip,
  check the NCU chip list and use a release supporting the installed GPU and
  driver before changing kernel-module settings.
- A profile is attached to the exact measured binary, launch, device, and tool
  version in its receipt. It is not proof of semantic correctness.
