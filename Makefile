define HELP
Makefile commands:
    help:       List makefile commands

    test:       Runs PyTest tests
endef
export HELP

# Set BASH shell
SHELL:=/bin/bash

# Get terminal colors
_SUCCESS := "\033[32m%s\033[0m %s\n" # Green text for "printf"
_DANGER := "\033[31m%s\033[0m %s\n" # Red text for "printf"

# Respect pathing
export PWD=$(dir $(realpath $firstword $(MAKEFILE_LIST)))
PROJECT_DIR := $(if $(CI_PROJECT_DIR),$(CI_PROJECT_DIR:/=),$(PWD:/=/))
BUILD_DEPS ?= /tmp/.build/lambda/python

.PHONY := all
all: help

.PHONY := help
help:
	@echo "$$HELP"

.PHONY := test
test:
	@echo "Running tests for CustomLLM V2"
	@echo $(PROJECT_DIR)
	@echo $(ls)
	pytest

.PHONY := clean
clean:
	find -type d -name "__pycache__" -exec rm -rf {} +
	find -type d -name ".pytest_cache" -exec rm -rf {} +

