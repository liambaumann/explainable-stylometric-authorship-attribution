# Run Everything Script (not sure yet what should go in here)

#!/bin/bash
# runs the whole pipeline for one dataset. Every run is named after the dataset
# usage: bash run_all.sh <dataset>

# stop at the first error
set -e
DATASET=$1

python -m esaa.centroids --name $DATASET --dataset $DATASET
python -m occlusion.run --name $DATASET --centroids $DATASET --total all
python -m signatures.run --name $DATASET --dataset $DATASET --count all
# python -m matching.run --name $DATASET --signatures $DATASET --centroids $DATASET
# python -m matching.set_transformer --name $DATASET --signatures $DATASET --centroids $DATASET
