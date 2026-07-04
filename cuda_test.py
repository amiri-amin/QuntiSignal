#!/bin/bash
#import torch
#
#def print_cuda_details():
#    if torch.cuda.is_available():
#        print("CUDA is available.")
#        num_gpus = torch.cuda.device_count()
#        print(f"Number of GPUs: {num_gpus}")
#
#        for i in range(num_gpus):
#            gpu_name = torch.cuda.get_device_name(i)
#            gpu_capability = torch.cuda.get_device_capability(i)
#            gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)  # Convert bytes to GB
#            print(f"GPU {i}: {gpu_name}")
#            print(f"  Compute Capability: {gpu_capability[0]}.{gpu_capability[1]}")
#            print(f"  Total Memory: {gpu_memory:.2f} GB")
#            print(f"  CUDA Version: {torch.version.cuda}")
#    else:
#        print("CUDA is not available.")
#
#if __name__ == "__main__":
#    print_cuda_details()

#import os
#import torch
#
#def print_cuda_details():
#    print("Checking CUDA availability...")
#    if torch.cuda.is_available():
#        print("CUDA is available.")
#        num_gpus = torch.cuda.device_count()
#        print(f"Number of GPUs: {num_gpus}")
#
#        for i in range(num_gpus):
#            gpu_name = torch.cuda.get_device_name(i)
#            gpu_capability = torch.cuda.get_device_capability(i)
#            gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)  # Convert bytes to GB
#            print(f"GPU {i}: {gpu_name}")
#            print(f"  Compute Capability: {gpu_capability[0]}.{gpu_capability[1]}")
#            print(f"  Total Memory: {gpu_memory:.2f} GB")
#            print(f"  CUDA Version: {torch.version.cuda}")
#    else:
#        print("CUDA is not available.")
#
#if __name__ == "__main__":
#    print("Running on node:", os.uname().nodename)
#    print("CUDA_VISIBLE_DEVICES:", os.getenv("CUDA_VISIBLE_DEVICES", "Not Set"))
#    print_cuda_details()

#import torch
#
#if torch.cuda.is_available():
#    print("CUDA is available on this system.")
#    print("GPU Device Name:", torch.cuda.get_device_name(0))  # Get the name of the first GPU
#    print("CUDA Version:", torch.version.cuda)  # Get the CUDA version
#else:
#    print("CUDA is not available on this system.")



import os
import torch

def print_cuda_details():
    print("Checking CUDA availability...")
    if torch.cuda.is_available():
        print("CUDA is available.")
        num_gpus = torch.cuda.device_count()
        print(f"Number of GPUs: {num_gpus}")

        for i in range(num_gpus):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_capability = torch.cuda.get_device_capability(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)  # Convert bytes to GB
            print(f"GPU {i}: {gpu_name}")
            print(f"  Compute Capability: {gpu_capability[0]}.{gpu_capability[1]}")
            print(f"  Total Memory: {gpu_memory:.2f} GB")
            print(f"  CUDA Version: {torch.version.cuda}")
    else:
        print("CUDA is not available.")

if __name__ == "__main__":
    print("Running on node:", os.uname().nodename)
    print("CUDA_VISIBLE_DEVICES:", os.getenv("CUDA_VISIBLE_DEVICES", "Not Set"))
    print("Torch CUDA version:", torch.version.cuda)
    print("Torch version:", torch.__version__)
    print("CUDA devices available:", torch.cuda.device_count())
    
    print_cuda_details()


print("----------------------------------[test]---------------------------------------\n")
import torch

def simple_gpu_test():
    print("Running a simple GPU test...")
    
    # Create a small tensor and move it to GPU
    x = torch.rand(10000, 10000).to('cuda')
    y = torch.rand(10000, 10000).to('cuda')
    
    # Perform a matrix multiplication
    result = torch.matmul(x, y)
    
    # Print the result's device to ensure it's on GPU
    print("Computation result device:", result.device)
    print("Computation result shape:", result.shape)

if __name__ == "__main__":
    simple_gpu_test()
