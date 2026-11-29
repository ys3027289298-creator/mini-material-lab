CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: alpha

alpha: src/alpha.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: alpha
	./alpha

clean:
	rm -f alpha
