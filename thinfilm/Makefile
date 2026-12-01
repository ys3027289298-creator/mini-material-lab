CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: thinfilm

thinfilm: src/thinfilm.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: thinfilm
	./thinfilm

clean:
	rm -f thinfilm
