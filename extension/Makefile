CC ?= gcc
CFLAGS ?= -O3 -fPIC -shared

all: grid.so

grid.so: grid.c
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f *.so
