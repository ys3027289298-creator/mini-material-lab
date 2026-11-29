CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: cutout

cutout: src/cutout.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: cutout
	./cutout

clean:
	rm -f cutout
