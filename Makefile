CC ?= cc
CXX ?= c++
NVCC ?= nvcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic
SM ?= 89
OUT := runs/native

.PHONY: native cuda check
native: $(OUT)/sweep
cuda: $(OUT)/sweep-sm$(SM)
check: native
	python -m unittest discover -s tests -v
	python -m emmy_moe.native

$(OUT):
	mkdir -p $@
$(OUT)/pager.o: native/pager.c native/pager.h | $(OUT)
	$(CC) $(CFLAGS) -c $< -o $@
$(OUT)/sweep: native/sweep.cpp native/pager.h $(OUT)/pager.o
	$(CXX) $(CXXFLAGS) $< $(OUT)/pager.o -o $@
$(OUT)/sweep-sm$(SM): native/sweep.cpp native/coverage.cu native/pager.h $(OUT)/pager.o
	$(NVCC) -std=c++17 -O3 -arch=sm_$(SM) -DUSE_CUDA native/sweep.cpp native/coverage.cu $(OUT)/pager.o -o $@
