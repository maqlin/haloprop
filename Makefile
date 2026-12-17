CXX = g++
CXXFLAGS = -O2 -std=c++14 -fPIC -Wall -fopenmp -Icpp
LDFLAGS = -shared -fopenmp

SRC = cpp/spin_kernel.cpp
OUT = src/haloprop/libhaloprop.so

.PHONY: all clean

all: $(OUT)

$(OUT): $(SRC) cpp/third_party/fast3tree.c
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $(SRC)

clean:
	rm -f $(OUT)
