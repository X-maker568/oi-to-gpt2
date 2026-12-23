CXX ?= g++
CXXFLAGS ?= -O2 -std=c++11 -Wall -Wextra -Wpedantic
ifeq ($(OS),Windows_NT)
EXE := .exe
PYTHON ?= python
else
PYTHON ?= python3
endif

PROGRAM := build/gpt2$(EXE)
OBJECTS := build/main.o build/math_ops.o build/loader.o build/test.o
EXERCISES := A1 A2 A2_vector A3 A4 A5 A6 A7
SOLUTIONS := $(addprefix build/,$(addsuffix $(EXE),$(EXERCISES)))

.PHONY: all exercises test
all: $(PROGRAM)

build:
	mkdir build

$(PROGRAM): $(OBJECTS)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

# Here the linker gets all four objects. F11 on main.cpp includes the other three files instead.
build/%.o: %.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -DGPT2_SEPARATE_BUILD -MMD -MP -c $< -o $@

exercises: $(SOLUTIONS)

$(SOLUTIONS): build/%$(EXE): exercises/%.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

test: all exercises
	$(PYTHON) tests/run.py

-include $(OBJECTS:.o=.d)
