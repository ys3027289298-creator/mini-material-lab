CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: specularaa

specularaa: src/specularaa.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: specularaa
	./specularaa

clean:
	rm -f specularaa
