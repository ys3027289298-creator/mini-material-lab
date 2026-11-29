CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: vertexfmt

vertexfmt: src/vertexfmt.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: vertexfmt
	./vertexfmt

report: vertexfmt
	./vertexfmt report

clean:
	rm -f vertexfmt
