CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: antitile

antitile: src/antitile.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: antitile
	./antitile

clean:
	rm -f antitile
