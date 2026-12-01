CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: aniso

aniso: src/aniso.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: aniso
	./aniso

clean:
	rm -f aniso
