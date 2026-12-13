# Hardware and runtime

Development used a Windows host with an Intel Core i7-10750H, 6 physical cores, 12 logical processors, about 16 GiB RAM and a CPU-only PyTorch 2.9.1 runtime. The workers use one PyTorch compute thread each. The per-run JSON budget records counts, parameter count, CPU wall time and mean/p95 decision latency. Runtime comparisons are sensitive to concurrent workers and exclude external replay from policy scoring time.
