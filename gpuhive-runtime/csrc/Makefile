CXX ?= g++
NVCC ?= nvcc

CXXFLAGS = -O3 -fPIC -std=c++20 -pthread -I./include
LDFLAGS = -shared

OUT_DIR = ../lib
TARGET = $(OUT_DIR)/libgpuhive_exec.so

SOURCES_COMMON = src/exec_c_api.cpp src/cpu_backend.cpp src/kernels.cpp src/memory_pool.cpp
CUDA_SOURCE = src/cuda_backend.cu

# Check if nvcc is available and functional
NVCC_EXISTS := $(shell which $(NVCC) 2>/dev/null)

all: $(TARGET)

ifeq ($(NVCC_EXISTS),)
# CPU simulation build (standard g++)
$(TARGET): $(SOURCES_COMMON)
	@mkdir -p $(OUT_DIR)
	@echo "[+] Compiling libgpuhive_exec.so using $(CXX) (CPU simulation backend)..."
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(SOURCES_COMMON) -o $@
	@echo "[+] Successfully built $(TARGET) (CPU Backend)"
else
# Full CUDA build
NVCCFLAGS = -O3 -std=c++20 -DUSE_CUDA -Xcompiler -fPIC -I./include

$(TARGET): $(SOURCES_COMMON) $(CUDA_SOURCE)
	@mkdir -p $(OUT_DIR)
	@echo "[+] Compiling libgpuhive_exec.so using $(NVCC) (Native CUDA backend)..."
	$(NVCC) $(NVCCFLAGS) -shared $(SOURCES_COMMON) $(CUDA_SOURCE) -o $@
	@echo "[+] Successfully built $(TARGET) (CUDA Backend)"
endif

clean:
	rm -rf $(OUT_DIR)/*.so *.o

.PHONY: all clean
