# Linux / кластер: MPI-компилятор (mpicc из Open MPI или MPICH) и OpenMP. Под Windows — build.bat.
MPICC ?= mpicc
CFLAGS ?= -O2 -fopenmp -Wall
LDLIBS = -lm
PROGRAMS = bin/hello_hybrid bin/matvec_hybrid bin/cg_hybrid

all: $(PROGRAMS)

bin/%: src/%.c src/common.h
	@mkdir -p bin
	$(MPICC) $(CFLAGS) -o $@ $< $(LDLIBS)

clean:
	rm -rf bin

.PHONY: all clean
