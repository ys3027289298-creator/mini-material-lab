CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: bands

bands: src/bands.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: bands
	./bands

clean:
	rm -f bands
