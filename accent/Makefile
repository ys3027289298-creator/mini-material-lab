CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: accent

accent: src/accent.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: accent
	./accent

clean:
	rm -f accent
