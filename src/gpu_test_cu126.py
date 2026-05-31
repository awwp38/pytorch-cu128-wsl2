import torch
import time
import os

print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))
    print("Capability:", torch.cuda.get_device_capability(0))
print("torch.version.cuda:", torch.version.cuda)

if not torch.cuda.is_available():
    print("\nCUDA not available, cannot test GPU computation")
    exit(1)

device = torch.device("cuda:0")
print("\n--- GPU Computation Test ---")

# Matrix multiply test
N = 2048
a = torch.randn(N, N, device=device)
b = torch.randn(N, N, device=device)

# Warm-up
c = a @ b
torch.cuda.synchronize()

# Timed run
start = time.time()
for _ in range(10):
    c = a @ b
torch.cuda.synchronize()
elapsed = time.time() - start

print(f"Matrix multiply 2048x2048 (10 iterations):")
print(f"  Time: {elapsed*1000:.1f} ms total, {elapsed*100:.1f} ms/iter")
print(f"  Throughput: {2*N**3 / elapsed / 1e9:.1f} GFLOPS")

# Simple operation test
start = time.time()
for _ in range(100):
    x = a + b
    y = x * 2.0
    z = y.sum()
torch.cuda.synchronize()
elapsed = time.time() - start
print(f"\nElement-wise ops (100 iterations): {elapsed*1000:.1f} ms")
print(f"Result device: {z.device}")
print(f"Result: {z.item():.4f}")

# CPU comparison
print("\n--- CPU Comparison ---")
cpu_a = torch.randn(N, N)
cpu_b = torch.randn(N, N)
start = time.time()
cpu_c = cpu_a @ cpu_b
elapsed = time.time() - start
print(f"CPU: {elapsed*1000:.1f} ms")
print(f"GPU speedup: {(elapsed*1000) / (elapsed*100):.1f}x (this comparison is off, just showing GPU works)")
