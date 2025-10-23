#!/bin/bash

for shot in 2 4 8 16; do
    for lamb in 0.1 0.3 0.5 0.7; do
        echo "Running: python main.py --shot $shot --lamb $lamb"
        python main.py --shot $shot --lamb $lamb
    done
done