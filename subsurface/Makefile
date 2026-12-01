CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: subsurface

subsurface: src/subsurface.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: subsurface
	./subsurface

clean:
	rm -f subsurface
