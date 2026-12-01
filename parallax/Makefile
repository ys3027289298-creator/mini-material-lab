CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: parallax

parallax: src/parallax.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: parallax
	./parallax

clean:
	rm -f parallax
