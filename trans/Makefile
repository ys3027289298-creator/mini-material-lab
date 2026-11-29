CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: trans

trans: src/trans.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: trans
	./trans

clean:
	rm -f trans
