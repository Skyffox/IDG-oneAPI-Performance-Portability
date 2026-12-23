# Reference gridder, parallelised with OpenMP.
CXX = icpx

# CPU build (tuned on an Intel i5).
CXXFLAGS_CPU = -std=c++17 -march=native -O3 -fiopenmp

# GPU build with OpenMP offloading (tuned on an Intel Iris Xe).
CXXFLAGS_GPU = -std=c++17 -march=native -O3 -fiopenmp -fopenmp-targets=spir64

# `make PARAMS=big` builds with the big parameter set (see common/parameters.h).
ifeq ($(PARAMS),big)
CXXFLAGS_CPU += -DIDG_BIG_PARAM
CXXFLAGS_GPU += -DIDG_BIG_PARAM
endif

SOURCES = gridder.cpp init.cpp run-gridder.cpp

# The build targets are phony, so a change of PARAMS always rebuilds.
.PHONY: all gridder-cpu gridder-gpu clean

all: gridder-cpu gridder-gpu

gridder-cpu:
	$(CXX) $(CXXFLAGS_CPU) -o run-gridder-cpu $(SOURCES)

gridder-gpu:
	$(CXX) $(CXXFLAGS_GPU) -o run-gridder-gpu $(SOURCES)

clean:
	rm -f run-gridder-cpu run-gridder-gpu
