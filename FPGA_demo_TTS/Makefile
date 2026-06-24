# Makefile for FPGA_demo_TTS host programs
#
# Requires a C++17 compiler (g++ or clang++).
# Does not link against any FPGA runtime yet; those libraries should be added
# when the PCIe/DMA driver or Xilinx/Intel runtime is integrated.

CXX ?= g++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra

TARGETS = tts_fpga_demo tts_throughput

all: $(TARGETS)

tts_fpga_demo: tts_fpga_demo.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

tts_throughput: tts_throughput.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -f $(TARGETS)

.PHONY: all clean
