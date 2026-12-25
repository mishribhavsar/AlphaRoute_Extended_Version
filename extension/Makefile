CC ?= gcc
CFLAGS ?= -O3 -fPIC -shared

all: grid.so connlib.so tconnlib.so

grid.so: grid.c
	$(CC) $(CFLAGS) -o $@ $<

connlib.so: conn.c
	$(CC) $(CFLAGS) -o $@ $<

tconnlib.so: tconn.c
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f *.so
