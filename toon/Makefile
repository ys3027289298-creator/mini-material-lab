CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: toon

toon: src/toon.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: toon
	./toon

clean:
	rm -f toon
