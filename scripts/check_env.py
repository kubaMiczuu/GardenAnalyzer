import sys
import time
import torch
import cv2
import ultralytics

print(sys.version)
print(torch.__version__)
print(cv2.__version__)
print(ultralytics.__version__)

if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
    print(torch.version.cuda)
else:
    print("No CUDA available")
    sys.exit(1)

size = 4000
a_cpu = torch.randn(size, size)
b_cpu = torch.randn(size, size)
start = time.perf_counter()

c_cpu = a_cpu @ b_cpu
cpu_time = time.perf_counter() - start

a_gpu = a_cpu.to("cuda")
b_gpu = b_cpu.to("cuda")
_ = a_gpu @ b_gpu
torch.cuda.synchronize()
start = time.perf_counter()

c_gpu = a_gpu @ b_gpu
torch.cuda.synchronize()
gpu_time = time.perf_counter() - start

print(f"CPU: {cpu_time:.4f}s")
print(f"GPU: {gpu_time:.4f}s")
print(f"CPU/GPU: {cpu_time / gpu_time:.4f} times faster than CPU")

