# Accuracy comparison of the stored subgrids of every implementation.
CXX = dpcpp
CXXFLAGS = -std=c++17 -march=native -O3

# `make PARAMS=big` builds with the big parameter set (see common/parameters.h).
ifeq ($(PARAMS),big)
CXXFLAGS += -DIDG_BIG_PARAM
endif

# The build target is phony, so a change of PARAMS always rebuilds.
.PHONY: all compare clean

all: compare

compare:
	$(CXX) $(CXXFLAGS) -o run-compare compare.cpp

clean:
	rm -f run-compare
