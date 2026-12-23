# SYCL gridder that moves its data with buffers and accessors.
CXX = dpcpp
CXXFLAGS = -std=c++17 -march=native -O3 -fsycl

# `make PARAMS=big` builds with the big parameter set (see common/parameters.h).
ifeq ($(PARAMS),big)
CXXFLAGS += -DIDG_BIG_PARAM
endif

SOURCES = gridder.dp.cpp ../common/init.dp.cpp run-gridder.dp.cpp

# The build target is phony, so a change of PARAMS always rebuilds.
.PHONY: all gridder clean

all: gridder

gridder:
	$(CXX) $(CXXFLAGS) -o run-gridder $(SOURCES)

clean:
	rm -f run-gridder
