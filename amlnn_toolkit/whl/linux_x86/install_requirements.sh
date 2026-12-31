#!/bin/bash
for req in $(cat requirements_x86_64.txt); do pip install $req; done
