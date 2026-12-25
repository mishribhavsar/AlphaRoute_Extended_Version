CC ?= gcc
CFLAGS ?= -O3 -fPIC -shared

all: grid.so connlib.so

grid.so: grid.c
	$(CC) $(CFLAGS) -o $@ $<

connlib.so: conn.c
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f *.so
