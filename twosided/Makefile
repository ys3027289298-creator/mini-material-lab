CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: twosided

twosided: src/twosided.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: twosided
	./twosided

clean:
	rm -f twosided
