CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: wet

wet: src/wet.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: wet
	./wet

clean:
	rm -f wet
