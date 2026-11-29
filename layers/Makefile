CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: layers

layers: src/layers.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: layers
	./layers

clean:
	rm -f layers
