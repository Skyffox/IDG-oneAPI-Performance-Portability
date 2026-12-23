# Build every implementation and the compare tool. `make PARAMS=big` builds with the big parameter set.
SUBDIRS = reference buffer implicit compare

.PHONY: all clean $(SUBDIRS)

all: $(SUBDIRS)

$(SUBDIRS):
	$(MAKE) -C $@ PARAMS=$(PARAMS)

clean:
	for dir in $(SUBDIRS); do $(MAKE) -C $$dir clean || exit 1; done
