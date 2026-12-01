CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: emissive

emissive: src/emissive.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: emissive
	./emissive

clean:
	rm -f emissive
