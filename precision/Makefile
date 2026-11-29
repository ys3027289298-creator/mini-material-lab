CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: precision

precision: src/precision.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: precision
	./precision

clean:
	rm -f precision
