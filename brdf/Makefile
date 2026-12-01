CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: brdf

brdf: src/brdf.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: brdf
	./brdf

clean:
	rm -f brdf
