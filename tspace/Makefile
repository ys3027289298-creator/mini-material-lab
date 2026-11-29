CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: tspace

tspace: src/tspace.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: tspace
	./tspace

clean:
	rm -f tspace
