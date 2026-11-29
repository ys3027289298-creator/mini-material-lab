CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: sss

sss: src/sss.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: sss
	./sss

clean:
	rm -f sss
