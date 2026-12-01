CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: detail

detail: src/detail.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: detail
	./detail

clean:
	rm -f detail
