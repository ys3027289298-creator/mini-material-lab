CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: roughness

roughness: src/roughness.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: roughness
	./roughness

clean:
	rm -f roughness

.PHONY: all test clean
