CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: wear

wear: src/wear.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: wear
	./wear

clean:
	rm -f wear
