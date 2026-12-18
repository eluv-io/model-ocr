IMAGE_NAME := ocr

TESTFILE_DIR=models-test-files/assets/image/ocr
export TESTFILE_DIR

DUMMY := $(shell git submodule update --init 1>&2)

include buildscripts/Makefile.tagger-model
