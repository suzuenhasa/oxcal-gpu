NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_75
CXXFLAGS = -O3 -arch=$(ARCH) -Xcompiler -Wall,-Wextra,-fopenmp

all: oxcal_gpu

oxcal_gpu: oxcal_gpu.cu
	$(NVCC) $(CXXFLAGS) oxcal_gpu.cu -o oxcal_gpu

clean:
	rm -f oxcal_gpu *.bin
