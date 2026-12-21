CXX = g++
CXXFLAGS = -O2 -std=c++14 -fPIC -Wall -fopenmp -Icpp
LDFLAGS = -shared -fopenmp

SRC = cpp/halo_prop.cpp cpp/galaxy_prop.cpp cpp/environment.cpp
OUT = src/cospart/libcospart.so

.PHONY: all clean

all: $(OUT)

$(OUT): $(SRC) cpp/geometry.h cpp/third_party/fast3tree.c
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $(SRC)

clean:
	rm -f $(OUT)
